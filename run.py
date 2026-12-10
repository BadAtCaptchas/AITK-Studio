import os
import sys
from dotenv import load_dotenv
# Load the .env file if it exists
load_dotenv()
default_hf_transfer = "0" if os.name == "nt" else "1"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = os.getenv("HF_HUB_ENABLE_HF_TRANSFER", default_hf_transfer)
# Xet can hang indefinitely mid-download; retain an explicit user override.
default_disable_xet = "1" if os.name == "nt" else "0"
os.environ["HF_HUB_DISABLE_XET"] = os.getenv(
    "HF_HUB_DISABLE_XET", default_disable_xet
)
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
# Keep OpenCV's bundled FFmpeg quiet by default while preserving an explicit
# user override for decoder diagnostics.
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "-8")
seed = None
if "SEED" in os.environ:
    try:
        seed = int(os.environ["SEED"])
    except ValueError:
        print(f"Invalid SEED value: {os.environ['SEED']}. SEED must be an integer.")

sys.path.insert(0, os.getcwd())
from aitk_telemetry import configure_telemetry_environment

configure_telemetry_environment()

from toolkit.attempt_process import register_attempt_process

register_attempt_process()
# must come before ANY torch or fastai imports
# import toolkit.cuda_malloc

from toolkit.network_policy import install_offline_network_guard
from toolkit.hf_download_progress import install_hf_download_progress

install_offline_network_guard()
install_hf_download_progress()

# set torch to trace mode
import torch
from toolkit.cuda_compat import check_blackwell_cuda_compatibility

check_blackwell_cuda_compatibility(torch)
    
# check if we have DEBUG_TOOLKIT in env
if os.environ.get("DEBUG_TOOLKIT", "0") == "1":
    torch.autograd.set_detect_anomaly(True)

# Linux NVIDIA integrated GPUs share system RAM; whole-module CPU offloads
# waste time and do not release physical memory. Tensor transfers stay intact.
from toolkit.util.unified_memory import apply_unified_memory_patches
apply_unified_memory_patches()

if seed is not None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

import argparse
from toolkit.job import get_job, run_job_instance
from toolkit.accelerator import get_accelerator
from toolkit.print import print_acc, setup_log_to_file
from toolkit.exceptions import JobStopRequested, UserFacingError

accelerator = get_accelerator()


def print_end_message(jobs_completed, jobs_failed, jobs_stopped=0):
    if not accelerator.is_main_process:
        return
    failure_string = f"{jobs_failed} failure{'' if jobs_failed == 1 else 's'}" if jobs_failed > 0 else ""
    completed_string = f"{jobs_completed} completed job{'' if jobs_completed == 1 else 's'}"
    stopped_string = f"{jobs_stopped} stopped job{'' if jobs_stopped == 1 else 's'}" if jobs_stopped > 0 else ""

    print_acc("")
    print_acc("========================================")
    print_acc("Result:")
    if len(completed_string) > 0:
        print_acc(f" - {completed_string}")
    if len(stopped_string) > 0:
        print_acc(f" - {stopped_string}")
    if len(failure_string) > 0:
        print_acc(f" - {failure_string}")
    print_acc("========================================")


def get_active_process(job):
    if job is None:
        return None
    return getattr(job, "active_process", None)


def mark_process_stopping(process, status=None, info=None):
    if process is None:
        return
    if hasattr(process, "is_stopping"):
        process.is_stopping = True
    if status is not None and hasattr(process, "update_status"):
        try:
            process.update_status(status, info)
        except Exception as e:
            print_acc(f"Error updating stop status: {e}")


def _report_fallback_ui_status(status: str, info: str):
    if not accelerator.is_main_process:
        return
    import os as _os

    job_id = (_os.environ.get("AITK_JOB_ID") or "").strip()
    if not job_id:
        return
    try:
        from toolkit.ui_database import UIJobStore

        sqlite_db_path = _os.environ.get("AITK_SQLITE_PATH", "./aitk_db.db")
        store = UIJobStore(job_id, sqlite_db_path)
        try:
            store.update_status(status, info)
        finally:
            store.close()
    except Exception as db_err:
        print_acc(f"Error reporting fallback UI status: {db_err}")


def run_process_error_handler(process, e):
    if process is None:
        if isinstance(e, (KeyboardInterrupt, JobStopRequested)):
            _report_fallback_ui_status("stopped", "Job stopped")
        else:
            _report_fallback_ui_status("error", str(e))
        return
    try:
        process.on_error(e)
    except Exception as e2:
        print_acc(f"Error running on_error: {e2}")


def main() -> int:
    parser = argparse.ArgumentParser()

    # require at lease one config file
    parser.add_argument(
        'config_file_list',
        nargs='+',
        type=str,
        help='Name of config file (eg: person_v1 for config/person_v1.json/yaml), or full path if it is not in config folder, you can pass multiple config files and run them all sequentially'
    )

    # flag to continue if failed job
    parser.add_argument(
        '-r', '--recover',
        action='store_true',
        help='Continue running additional jobs even if a job fails'
    )

    # flag to continue if failed job
    parser.add_argument(
        '-n', '--name',
        type=str,
        default=None,
        help='Name to replace [name] tag in config file, useful for shared config file'
    )
    
    parser.add_argument(
        '-l', '--log',
        type=str,
        default=None,
        help='Log file to write output to'
    )
    args = parser.parse_args()
    
    if args.log is not None:
        setup_log_to_file(args.log)

    config_file_list = args.config_file_list
    if len(config_file_list) == 0:
        raise Exception("You must provide at least one config file")

    jobs_completed = 0
    jobs_failed = 0
    jobs_stopped = 0

    if accelerator.is_main_process:
        print_acc(f"Running {len(config_file_list)} job{'' if len(config_file_list) == 1 else 's'}")

    for config_file in config_file_list:
        job = None
        try:
            job = get_job(config_file, args.name)
            run_job_instance(job)
            jobs_completed += 1
        except JobStopRequested as e:
            jobs_stopped += 1
            process = get_active_process(job)
            mark_process_stopping(process)
            run_process_error_handler(process, e)
            print_end_message(jobs_completed, jobs_failed, jobs_stopped)
            return 1 if jobs_failed else 0
        except UserFacingError as e:
            print_acc(f"Error running job: {e}")
            jobs_failed += 1
            run_process_error_handler(get_active_process(job), e)
            if not args.recover:
                print_end_message(jobs_completed, jobs_failed, jobs_stopped)
                raise SystemExit(1)
        except Exception as e:
            print_acc(f"Error running job: {e}")
            jobs_failed += 1
            run_process_error_handler(get_active_process(job), e)
            if not args.recover:
                print_end_message(jobs_completed, jobs_failed, jobs_stopped)
                raise e
        except KeyboardInterrupt as e:
            jobs_stopped += 1
            process = get_active_process(job)
            mark_process_stopping(process, "stopped", "Job stopped")
            run_process_error_handler(process, e)
            print_end_message(jobs_completed, jobs_failed, jobs_stopped)
            return 130

    print_end_message(jobs_completed, jobs_failed, jobs_stopped)
    return 1 if jobs_failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
