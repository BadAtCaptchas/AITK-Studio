from collections import OrderedDict
import os
from extensions_built_in.sd_trainer.SDTrainer import SDTrainer
import threading
import time
import signal
from toolkit.basic import flush
from toolkit.exceptions import JobStopRequested
from toolkit.print import print_acc
from toolkit.ui_database import UIJobStore
from toolkit.ui_progress import UIReportingMixin


class DiffusionTrainer(UIReportingMixin, SDTrainer):
    def __init__(self, process_id: int, job, config: OrderedDict, **kwargs):
        super(DiffusionTrainer, self).__init__(process_id, job, config, **kwargs)
        self.sqlite_db_path = self.config.get("sqlite_db_path", "./aitk_db.db")
        self.job_id = os.environ.get("AITK_JOB_ID", None)
        self.job_id = self.job_id.strip() if self.job_id is not None else None
        self.ui_job_store = UIJobStore(self.job_id, self.sqlite_db_path)
        self.is_ui_trainer = self.ui_job_store.available
        if self.is_ui_trainer:
            print(f"Using {self.ui_job_store.description}")
            print(f"Job ID: \"{self.job_id}\"")

        if self.is_ui_trainer:
            self.is_stopping = False
            if self._is_main_process():
                self._init_ui_reporting()
                self.update_status("running", "Starting")
            self._stop_watcher_started = False
            # self.start_stop_watcher(interval_sec=2.0)

    def _is_main_process(self) -> bool:
        accelerator = getattr(self, "accelerator", None)
        return True if accelerator is None else bool(getattr(accelerator, "is_main_process", True))

    def _num_processes(self) -> int:
        accelerator = getattr(self, "accelerator", None)
        return 1 if accelerator is None else int(getattr(accelerator, "num_processes", 1) or 1)

    def _broadcast_ui_decision(self, decision):
        if self._num_processes() <= 1:
            return decision
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            payload = [decision if self._is_main_process() else None]
            dist.broadcast_object_list(payload, src=0)
            return payload[0]
        return decision

    def start_stop_watcher(self, interval_sec: float = 5.0):
        """
        Start a daemon thread that periodically checks should_stop()
        and terminates the process immediately when triggered.
        """
        if not self.is_ui_trainer:
            return
        if getattr(self, "_stop_watcher_started", False):
            return
        self._stop_watcher_started = True
        t = threading.Thread(
            target=self._stop_watcher_thread, args=(interval_sec,), daemon=True
        )
        t.start()

    def _stop_watcher_thread(self, interval_sec: float):
        while True:
            try:
                if self.should_stop():
                    # Mark and update status (non-blocking; uses existing infra)
                    self.is_stopping = True
                    self.update_status("stopped", "Job stopped (remote)")
                    self._close_ui_reporting()
                    print("")
                    print("****************************************************")
                    print("    Stop signal received; terminating process.      ")
                    print("****************************************************")
                    if hasattr(signal, "raise_signal"):
                        signal.raise_signal(signal.SIGINT)
                    else:
                        os.kill(os.getpid(), signal.SIGINT)
                time.sleep(interval_sec)
            except Exception:
                time.sleep(interval_sec)


    def should_stop(self):
        if not self.is_ui_trainer:
            return False
        return self.ui_job_store.should_stop()

    def should_return_to_queue(self):
        if not self.is_ui_trainer:
            return False
        return self.ui_job_store.should_return_to_queue()

    def maybe_stop(self):
        if not self.is_ui_trainer:
            return
        if self._is_main_process():
            stop_requested = self.should_stop()
            return_to_queue = False if stop_requested else self.should_return_to_queue()
            decision = (stop_requested, return_to_queue)
        else:
            decision = (False, False)
        stop_requested, return_to_queue = self._broadcast_ui_decision(decision)
        if stop_requested:
            if self._is_main_process():
                self.update_status("stopped", "Job stopped")
            self.is_stopping = True
            raise JobStopRequested("Job stopped")
        if return_to_queue:
            if self._is_main_process():
                self.update_status("queued", "Job queued")
            self.is_stopping = True
            raise JobStopRequested("Job returning to queue", return_to_queue=True)

    def should_save(self):
        if not self.is_ui_trainer:
            return False
        return self.ui_job_store.should_save()

    def maybe_save(self):
        if not self.is_ui_trainer:
            return
        save_requested = self.should_save() if self._is_main_process() else False
        save_requested = bool(self._broadcast_ui_decision(save_requested))
        if not save_requested:
            return

        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and self._num_processes() > 1:
            accelerator.wait_for_everyone()
        if self._is_main_process():
            self.update_db_key("save_now", False)
        if self.progress_bar is not None:
            self.progress_bar.pause()
        print_acc(f"\nSaving at step {self.step_num}")
        if self.optimizer is not None and not getattr(self, '_accumulated_microbatches', 0):
            self.optimizer.zero_grad()
        self.save(self.step_num)
        self.ensure_params_requires_grad()
        flush()
        if self.progress_bar is not None:
            self.progress_bar.unpause()
        if accelerator is not None and self._num_processes() > 1:
            accelerator.wait_for_everyone()

    def maybe_sample(self):
        if not self.is_ui_trainer:
            return
        sample_requested = self.ui_job_store.consume_sample_request() if self._is_main_process() else False
        sample_requested = bool(self._broadcast_ui_decision(sample_requested))
        if not sample_requested:
            return

        accelerator = getattr(self, "accelerator", None)
        if accelerator is not None and self._num_processes() > 1:
            accelerator.wait_for_everyone()
        if self.progress_bar is not None:
            self.progress_bar.pause()
        try:
            print_acc(f"\nSampling at step {self.step_num}")
            if self.optimizer is not None and not getattr(self, '_accumulated_microbatches', 0):
                self.optimizer.zero_grad()
            if self.train_config.free_u:
                self.sd.pipeline.disable_freeu()
            self.sample(self.step_num)
        finally:
            try:
                if self.train_config.unload_text_encoder:
                    self.sd.text_encoder_to('cpu')
                self.ensure_params_requires_grad()
                flush()
            finally:
                if self.progress_bar is not None:
                    self.progress_bar.unpause()
                if accelerator is not None and self._num_processes() > 1:
                    accelerator.wait_for_everyone()


    def on_error(self, e: Exception):
        super(DiffusionTrainer, self).on_error(e)
        if self.is_ui_trainer:
            try:
                self.update_db_key("step", self.last_save_step)
                if isinstance(e, (KeyboardInterrupt, JobStopRequested)):
                    # Expected stops should not let tqdm repaint a trailing
                    # progress line while the managed process is exiting.
                    self.is_stopping = True
                    progress_bar = getattr(self, "progress_bar", None)
                    if progress_bar is not None:
                        progress_bar.disable = True
                        progress_bar.close()
                    if (
                        isinstance(e, KeyboardInterrupt)
                        and self.accelerator.is_main_process
                    ):
                        self.update_status("stopped", "Job stopped")
                elif self.accelerator.is_main_process and not self.is_stopping:
                    self.update_status("error", str(e))
                self.flush_ui_reporting()
            except Exception as db_err:
                print(f"[AITK] Warning: failed to update DB during error handling: {db_err}")
            finally:
                self._close_ui_reporting()
                self.ui_job_store.close()

    def handle_timing_print_hook(self, timing_dict):
        # pull the rate from the progress bar's EMA so the UI matches it exactly
        rate = None  # iter/sec
        if self.progress_bar is not None:
            rate = self.progress_bar.format_dict.get("rate")
        if rate:
            if rate >= 1:
                self.update_db_key("speed_string", f"{rate:.2f} iter/sec")
            else:
                self.update_db_key("speed_string", f"{1 / rate:.2f} sec/iter")
            return
        # fallback: bar not available yet (no rate until its first refresh)
        if "train_loop" not in timing_dict:
            print("train_loop not found in timing_dict", timing_dict)
            return
        seconds_per_iter = timing_dict["train_loop"]
        # determine iter/sec or sec/iter
        if seconds_per_iter < 1:
            iters_per_sec = 1 / seconds_per_iter
            self.update_db_key("speed_string", f"{iters_per_sec:.2f} iter/sec")
        else:
            self.update_db_key(
                "speed_string", f"{seconds_per_iter:.2f} sec/iter")

    def done_hook(self):
        super(DiffusionTrainer, self).done_hook()
        if self.is_ui_trainer:
            if self._is_main_process():
                self.update_status("completed", "Training completed")
                # Wait for all async operations to finish before shutting down
                self.flush_ui_reporting()
            self._close_ui_reporting()
            self.ui_job_store.close()

    def end_step_hook(self):
        super(DiffusionTrainer, self).end_step_hook()
        if self.is_ui_trainer:
            if self._is_main_process():
                self.update_step()
            self.maybe_stop()
            self.maybe_save()
            self.maybe_sample()

    def hook_before_model_load(self):
        super().hook_before_model_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            if self._is_main_process():
                self.update_status("running", "Loading model")

    def before_dataset_load(self):
        super().before_dataset_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            if self._is_main_process():
                self.update_status("running", "Loading dataset")

    def hook_before_train_loop(self):
        super().hook_before_train_loop()
        if self.is_ui_trainer:
            self.maybe_stop()
            if self._is_main_process():
                self.update_step()
                self.update_status("running", "Training")
                self.timer.add_after_print_hook(self.handle_timing_print_hook)

    def status_update_hook_func(self, string):
        self.update_status("running", string)

    def hook_after_sd_init_before_load(self):
        super().hook_after_sd_init_before_load()
        if self.is_ui_trainer:
            self.maybe_stop()
            self.sd.add_status_update_hook(self.status_update_hook_func)

    def sample_step_hook(self, img_num, total_imgs):
        super().sample_step_hook(img_num, total_imgs)
        if self.is_ui_trainer:
            self.maybe_stop()
            self.update_status(
                "running", f"Generating images - {img_num + 1}/{total_imgs}")

    def sample(self, step=None, is_first=False):
        self.maybe_stop()
        total_imgs = len(self.sample_config.prompts)
        self.update_status("running", f"Generating images - 0/{total_imgs}")
        super().sample(step, is_first)
        self.maybe_stop()
        self.update_status("running", "Training")

    def save(self, step=None):
        self.maybe_stop()
        self.update_status("running", "Saving model")
        super().save(step)
        self.update_db_key("step", self.last_save_step)
        self.flush_ui_reporting()
        self.maybe_stop()
        self.update_status("running", "Training")
