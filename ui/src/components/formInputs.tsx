'use client';

import React, { forwardRef } from 'react';
import classNames from 'classnames';
import Select from 'react-select';
import { CircleHelp } from 'lucide-react';
import { getDoc } from '@/docs';
import { openDoc } from '@/components/DocModal';
import { ConfigDoc, GroupedSelectOption, SelectOption } from '@/types';



const labelClasses = 'flex min-h-7 items-center text-xs font-medium mb-1.5 mt-3 text-gray-300';
const inputClasses =
  'w-full text-sm px-3 py-2 bg-gray-950 border border-gray-700 rounded-md text-gray-100 placeholder:text-gray-500 focus:ring-2 focus:ring-brand-400/30 focus:border-brand-400';
const getDocTooltip = (doc: ConfigDoc) => doc.tooltip || (typeof doc.title === 'string' ? doc.title : 'Open help');

export interface InputProps {
  id?: string;
  error?: string;
  hint?: string;
  label?: string;
  docKey?: string | null;
  doc?: ConfigDoc | null;
  className?: string;
  placeholder?: string;
  required?: boolean;
}

export interface TextInputProps extends InputProps {
  value: string;
  onChange: (value: string) => void;
  type?: 'text' | 'password';
  disabled?: boolean;
}

export const TextInput = forwardRef<HTMLInputElement, TextInputProps>((props: TextInputProps, ref) => {
  const { label, value, onChange, placeholder, required, disabled, type = 'text', className, docKey = null } = props;
  const generatedId = React.useId();
  const fieldId = props.id || generatedId;
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }
  return (
    <div data-field-label={typeof label === 'string' ? label : undefined} className={classNames(className)}>
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <input
        id={fieldId}
        aria-invalid={Boolean(props.error)}
        aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
        ref={ref}
        type={type}
        aria-label={label || placeholder}
        value={value}
        onChange={e => {
          if (!disabled) onChange(e.target.value);
        }}
        className={`${inputClasses} ${disabled ? 'opacity-30 cursor-not-allowed' : ''}`}
        placeholder={placeholder}
        required={required}
        disabled={disabled}
      />
      {(props.error || props.hint) && (
        <p
          id={`${fieldId}-feedback`}
          className={`mt-2 text-xs ${props.error ? 'text-rose-400' : 'text-gray-400'}`}
          role={props.error ? 'alert' : undefined}
        >
          {props.error || props.hint}
        </p>
      )}
    </div>
  );
});

// 👇 Helpful for debugging
TextInput.displayName = 'TextInput';

export interface TextAreaInputProps extends InputProps {
  value: string;
  onChange: (value: string) => void;
  disabled?: boolean;
  rows?: number;
}

export const TextAreaInput = forwardRef<HTMLTextAreaElement, TextAreaInputProps>((props: TextAreaInputProps, ref) => {
  const { label, value, onChange, placeholder, required, disabled, rows = 4, className, docKey = null } = props;
  const generatedId = React.useId();
  const fieldId = props.id || generatedId;
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }
  return (
    <div data-field-label={typeof label === 'string' ? label : undefined} className={classNames(className)}>
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <textarea
        id={fieldId}
        aria-invalid={Boolean(props.error)}
        aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
        ref={ref}
        aria-label={label || placeholder}
        value={value}
        onChange={e => {
          if (!disabled) onChange(e.target.value);
        }}
        className={`${inputClasses} ${disabled ? 'opacity-30 cursor-not-allowed' : ''}`}
        placeholder={placeholder}
        required={required}
        disabled={disabled}
        rows={rows}
      />
      {(props.error || props.hint) && (
        <p
          id={`${fieldId}-feedback`}
          className={`mt-2 text-xs ${props.error ? 'text-rose-400' : 'text-gray-400'}`}
          role={props.error ? 'alert' : undefined}
        >
          {props.error || props.hint}
        </p>
      )}
    </div>
  );
});

TextAreaInput.displayName = 'TextAreaInput';

export interface NumberInputProps extends InputProps {
  value: number | null;
  onChange: (value: number | null) => void;
  min?: number;
  max?: number;
  // when true, clearing the input calls onChange(null) instead of being ignored
  allowEmpty?: boolean;
}

export const NumberInput = (props: NumberInputProps) => {
  const { label, value, onChange, placeholder, required, min, max, allowEmpty, docKey = null } = props;
  const generatedId = React.useId();
  const fieldId = props.id || generatedId;
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }

  // Add controlled internal state to properly handle partial inputs
  const [inputValue, setInputValue] = React.useState<string | number>(value ?? '');

  // Reconcile an external change before rendering; preserve partial typed input
  // while the parent continues to supply the same numeric value.
  const [previousValue, setPreviousValue] = React.useState(value);
  if (!Object.is(previousValue, value)) {
    setPreviousValue(value);
    setInputValue(value ?? '');
  }

  return (
    <div data-field-label={typeof label === 'string' ? label : undefined} className={classNames(props.className)}>
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <input
        id={fieldId}
        aria-invalid={Boolean(props.error)}
        aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
        type="number"
        aria-label={label || placeholder}
        value={inputValue}
        onChange={e => {
          const rawValue = e.target.value;

          // Update the input display with the raw value
          setInputValue(rawValue);

          // Handle empty or partial inputs
          if (rawValue === '' || rawValue === '-') {
            // For empty or partial negative input, don't call onChange yet
            if (rawValue === '' && allowEmpty) {
              onChange(null);
            }
            return;
          }

          const numValue = Number(rawValue);

          // Only apply constraints and call onChange when we have a valid number
          if (!isNaN(numValue)) {
            let constrainedValue = numValue;

            // Apply min/max constraints if they exist
            if (min !== undefined && constrainedValue < min) {
              constrainedValue = min;
            }
            if (max !== undefined && constrainedValue > max) {
              constrainedValue = max;
            }

            onChange(constrainedValue);
          }
        }}
        className={inputClasses}
        placeholder={placeholder}
        required={required}
        min={min}
        max={max}
        step="any"
      />
      {(props.error || props.hint) && (
        <p
          id={`${fieldId}-feedback`}
          className={`mt-2 text-xs ${props.error ? 'text-rose-400' : 'text-gray-400'}`}
          role={props.error ? 'alert' : undefined}
        >
          {props.error || props.hint}
        </p>
      )}
    </div>
  );
};

export interface SelectInputProps extends InputProps {
  value: string;
  disabled?: boolean;
  onChange: (value: string) => void;
  options: GroupedSelectOption[] | SelectOption[];
}

export const SelectInput = (props: SelectInputProps) => {
  const { label, value, onChange, options, docKey = null } = props;
  const generatedId = React.useId();
  const fieldId = props.id || generatedId;
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }
  let selectedOption: SelectOption | undefined;
  if (options && options.length > 0) {
    // see if grouped options
    if ('options' in options[0]) {
      selectedOption = (options as GroupedSelectOption[])
        .flatMap(group => group.options)
        .find(opt => opt.value === value);
    } else {
      selectedOption = (options as SelectOption[]).find(opt => opt.value === value);
    }
  }
  return (
    <div
      data-field-label={label}
      className={classNames(props.className, {
        'opacity-30 cursor-not-allowed': props.disabled,
      })}
    >
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <Select
        inputId={fieldId}
        aria-invalid={Boolean(props.error)}
        aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
        aria-label={props.label || props.placeholder}
        value={selectedOption}
        options={options}
        isDisabled={props.disabled}
        className="aitk-react-select-container"
        classNamePrefix="aitk-react-select"
        menuPosition="fixed"
        menuPlacement="auto"
        onChange={selected => {
          if (selected) {
            onChange((selected as { value: string }).value);
          }
        }}
      />
      {(props.error || props.hint) && (
        <p
          id={`${fieldId}-feedback`}
          className={`mt-2 text-xs ${props.error ? 'text-rose-400' : 'text-gray-400'}`}
          role={props.error ? 'alert' : undefined}
        >
          {props.error || props.hint}
        </p>
      )}
    </div>
  );
};

export interface CreatableSelectInputProps extends InputProps {
  value: string;
  disabled?: boolean;
  onChange: (value: string) => void;
  options: GroupedSelectOption[] | SelectOption[];
}

const CUSTOM_SELECT_VALUE = '__custom__';

export const CreatableSelectInput = (props: CreatableSelectInputProps) => {
  const { label, value, onChange, options, docKey = null } = props;
  const generatedId = React.useId();
  const fieldId = props.id || generatedId;
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }

  // Check if current value matches any predefined option
  let isInOptions = false;
  if (options && options.length > 0) {
    if ('options' in options[0]) {
      isInOptions = (options as GroupedSelectOption[]).flatMap(g => g.options).some(opt => opt.value === value);
    } else {
      isInOptions = (options as SelectOption[]).some(opt => opt.value === value);
    }
  }

  const hasValue = value !== undefined && value !== null && value !== '';
  const [userChoseCustom, setUserChoseCustom] = React.useState(false);
  const isCustom = userChoseCustom ? !hasValue || !isInOptions : !isInOptions && hasValue;
  const customInputRef = React.useRef<HTMLInputElement>(null);

  // Build select options with "Custom" at the top
  const customOption: SelectOption = { value: CUSTOM_SELECT_VALUE, label: 'Custom' };
  const selectOptions = React.useMemo(() => {
    if (options && options.length > 0 && 'options' in options[0]) {
      return [{ label: '', options: [customOption] }, ...(options as GroupedSelectOption[])];
    }
    return [customOption, ...(options as SelectOption[])];
  }, [options]);

  const selectedOption = isCustom
    ? customOption
    : (() => {
        if (!options || options.length === 0) return undefined;
        if ('options' in options[0]) {
          return (options as GroupedSelectOption[]).flatMap(g => g.options).find(opt => opt.value === value);
        }
        return (options as SelectOption[]).find(opt => opt.value === value);
      })();

  return (
    <div
      data-field-label={label}
      className={classNames(props.className, {
        'opacity-30 cursor-not-allowed': props.disabled,
      })}
    >
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}
      <div className="flex min-w-0 gap-2">
        <div className={isCustom ? 'min-w-0 w-1/3' : 'min-w-0 w-full'}>
          <Select
            inputId={fieldId}
            aria-invalid={Boolean(props.error)}
            aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
            value={selectedOption}
            options={selectOptions}
            isDisabled={props.disabled}
            className="aitk-react-select-container"
            classNamePrefix="aitk-react-select"
            formatOptionLabel={(option: unknown) => {
              const opt = option as SelectOption;
              return opt.value === CUSTOM_SELECT_VALUE ? (
                <span className="opacity-50 italic">~ Custom ~</span>
              ) : (
                opt.label
              );
            }}
            onChange={selected => {
              if (selected) {
                const val = (selected as { value: string }).value;
                if (val === CUSTOM_SELECT_VALUE) {
                  setUserChoseCustom(true);
                  onChange('');
                  requestAnimationFrame(() => customInputRef.current?.focus());
                } else {
                  setUserChoseCustom(false);
                  onChange(val);
                }
              }
            }}
          />
        </div>
        {isCustom && (
          <input
            id={`${fieldId}-custom`}
            aria-label={`${label || 'Value'}: custom value`}
            aria-invalid={Boolean(props.error)}
            aria-describedby={props.error || props.hint ? `${fieldId}-feedback` : undefined}
            ref={customInputRef}
            type="text"
            value={value}
            onChange={e => onChange(e.target.value)}
            className={`${inputClasses} min-w-0 w-2/3`}
            placeholder={props.placeholder ?? 'Enter custom value'}
            disabled={props.disabled}
          />
        )}
      </div>
      {(props.error || props.hint) && (
        <p
          id={`${fieldId}-feedback`}
          className={`mt-2 text-xs ${props.error ? 'text-rose-400' : 'text-gray-400'}`}
          role={props.error ? 'alert' : undefined}
        >
          {props.error || props.hint}
        </p>
      )}
    </div>
  );
};

export interface CheckboxProps {
  label?: string | React.ReactNode;
  checked: boolean;
  onChange: (checked: boolean) => void;
  className?: string;
  required?: boolean;
  disabled?: boolean;
  docKey?: string | null;
  doc?: ConfigDoc | null;
}

export const Checkbox = (props: CheckboxProps) => {
  const { label, checked, onChange, required, disabled } = props;
  const fieldId = React.useId();
  let { doc } = props;
  if (!doc && props.docKey) {
    doc = getDoc(props.docKey);
  }

  const id = React.useId();

  return (
    <div
      data-field-label={typeof label === 'string' ? label : undefined}
      className={classNames('flex items-center gap-3', props.className)}
    >
      <button
        type="button"
        role="switch"
        id={id}
        aria-checked={checked}
        aria-required={required}
        disabled={disabled}
        onClick={() => !disabled && onChange(!checked)}
        className={classNames(
          'relative inline-flex h-6 w-11 flex-shrink-0 cursor-pointer rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus:outline-none focus:ring-2 focus:ring-brand-600 focus:ring-offset-2',
          checked ? 'bg-brand-500' : 'bg-gray-600',
          disabled ? 'opacity-50 cursor-not-allowed' : 'hover:bg-opacity-80',
        )}
      >
        <span className="sr-only">Toggle {label}</span>
        <span
          className={classNames(
            'pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow ring-0 transition duration-200 ease-in-out',
            checked ? 'translate-x-5' : 'translate-x-0',
          )}
        />
      </button>
      {label && (
        <>
          <label
            htmlFor={id}
            className={classNames(
              'text-sm font-medium cursor-pointer select-none',
              disabled ? 'text-gray-500' : 'text-gray-300',
            )}
          >
            {label}
          </label>
          {doc && (
            <button
              type="button"
              aria-label="Open field help"
              className="inline-block ml-1 rounded p-1 text-xs text-gray-400"
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline-block w-4 h-4 cursor-pointer" />
            </button>
          )}
        </>
      )}
    </div>
  );
};

interface FormGroupProps {
  label?: string;
  className?: string;
  docKey?: string | null;
  doc?: ConfigDoc | null;
  children: React.ReactNode;
}

export const FormGroup: React.FC<FormGroupProps> = props => {
  const { label, className, children, docKey = null } = props;
  const fieldId = React.useId();
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }
  return (
    <div data-field-label={typeof label === 'string' ? label : undefined} className={classNames(className)}>
      {label && (
        <div className={classNames(labelClasses, 'mb-2')}>
          {label}{' '}
          {doc && (
            <button
              type="button"
              aria-label="Open field help"
              className="inline-block ml-1 rounded p-1 text-xs text-gray-400"
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline-block w-4 h-4 cursor-pointer" />
            </button>
          )}
        </div>
      )}
      <div className="space-y-2">{children}</div>
    </div>
  );
};

export interface SliderInputProps extends InputProps {
  value: number;
  onChange: (value: number) => void;
  min: number;
  max: number;
  step?: number;
  disabled?: boolean;
  showValue?: boolean;
}

export const SliderInput: React.FC<SliderInputProps> = props => {
  const { label, value, onChange, min, max, step = 1, disabled, className, docKey = null, showValue = true } = props;
  const fieldId = React.useId();
  let { doc } = props;
  if (!doc && docKey) {
    doc = getDoc(docKey);
  }

  const trackRef = React.useRef<HTMLDivElement | null>(null);
  const [dragging, setDragging] = React.useState(false);

  const clamp = (v: number) => (v < min ? min : v > max ? max : v);
  const snapToStep = (v: number) => {
    if (!Number.isFinite(v)) return min;
    const steps = Math.round((v - min) / step);
    const snapped = min + steps * step;
    return clamp(Number(snapped.toFixed(6)));
  };

  const percent = React.useMemo(() => {
    if (max === min) return 0;
    const p = ((value - min) / (max - min)) * 100;
    return p < 0 ? 0 : p > 100 ? 100 : p;
  }, [value, min, max]);

  const calcFromClientX = React.useCallback(
    (clientX: number) => {
      const el = trackRef.current;
      if (!el || !Number.isFinite(clientX)) return;
      const rect = el.getBoundingClientRect();
      const width = rect.right - rect.left;
      if (!(width > 0)) return;

      // Clamp ratio to [0, 1] so it can never flip ends.
      const ratioRaw = (clientX - rect.left) / width;
      const ratio = ratioRaw <= 0 ? 0 : ratioRaw >= 1 ? 1 : ratioRaw;

      const raw = min + ratio * (max - min);
      onChange(snapToStep(raw));
    },
    [min, max, step, onChange],
  );

  const activeDragCleanupRef = React.useRef<(() => void) | null>(null);
  React.useEffect(() => {
    return () => {
      activeDragCleanupRef.current?.();
      activeDragCleanupRef.current = null;
    };
  }, []);

  // Mouse/touch pointer drag
  const onPointerDown = (e: React.PointerEvent) => {
    if (disabled) return;
    e.preventDefault();
    activeDragCleanupRef.current?.();

    const targetEl = e.currentTarget as HTMLElement;
    const pointerId = e.pointerId;
    // Capture the pointer so moves outside the element are still tracked correctly
    try {
      targetEl.setPointerCapture?.(pointerId);
    } catch {}

    setDragging(true);
    calcFromClientX(e.clientX);

    const handleMove = (ev: PointerEvent) => {
      ev.preventDefault();
      calcFromClientX(ev.clientX);
    };
    const cleanup = () => {
      window.removeEventListener('pointermove', handleMove);
      window.removeEventListener('pointerup', handleUp);
      window.removeEventListener('pointercancel', handleUp);
      if (activeDragCleanupRef.current === cleanup) {
        activeDragCleanupRef.current = null;
      }
    };
    const handleUp = () => {
      setDragging(false);
      // release capture if we got it
      try {
        targetEl.releasePointerCapture?.(pointerId);
      } catch {}
      cleanup();
    };

    activeDragCleanupRef.current = cleanup;
    window.addEventListener('pointermove', handleMove);
    window.addEventListener('pointerup', handleUp);
    window.addEventListener('pointercancel', handleUp);
  };

  return (
    <div className={classNames(className, disabled ? 'opacity-30 cursor-not-allowed' : '')}>
      {label && (
        <div className={labelClasses}>
          <label htmlFor={fieldId}>{label}</label>
          {doc && (
            <button
              type="button"
              className="ml-2 rounded p-1 text-gray-400"
              aria-label={`Help: ${label || 'field'}`}
              title={getDocTooltip(doc)}
              onClick={() => openDoc(doc)}
            >
              <CircleHelp className="inline h-4 w-4" aria-hidden="true" />
            </button>
          )}
        </div>
      )}

      <div className="flex items-center gap-3">
        <div className="flex-1">
          <div
            ref={trackRef}
            id={fieldId}
            role="slider"
            tabIndex={disabled ? -1 : 0}
            aria-label={label}
            aria-valuemin={min}
            aria-valuemax={max}
            aria-valuenow={value}
            aria-disabled={disabled}
            onKeyDown={event => {
              if (disabled) return;
              const next =
                event.key === 'Home'
                  ? min
                  : event.key === 'End'
                    ? max
                    : ['ArrowRight', 'ArrowUp'].includes(event.key)
                      ? value + step
                      : ['ArrowLeft', 'ArrowDown'].includes(event.key)
                        ? value - step
                        : null;
              if (next !== null) {
                event.preventDefault();
                onChange(snapToStep(next));
              }
            }}
            onPointerDown={onPointerDown}
            className={classNames(
              'relative w-full h-6 select-none outline-none',
              disabled ? 'pointer-events-none' : 'cursor-pointer',
            )}
          >
            {/* Thicker track */}
            <div className="pointer-events-none absolute left-0 right-0 top-1/2 -translate-y-1/2 h-3 rounded-sm bg-gray-800 border border-gray-700" />

            {/* Fill */}
            <div
              className="pointer-events-none absolute left-0 top-1/2 -translate-y-1/2 h-3 rounded-sm bg-brand-500"
              style={{ width: `${percent}%` }}
            />

            {/* Thumb */}
            <div
              className={classNames(
                'pointer-events-none absolute top-1/2 -translate-y-1/2 -ml-2',
                'h-4 w-4 rounded-full bg-white shadow border border-gray-300',
                'after:content-[""] after:absolute after:inset-[-6px] after:rounded-full after:bg-transparent', // expands hit area
                dragging ? 'ring-2 ring-brand-600' : '',
              )}
              style={{ left: `calc(${percent}% )` }}
            />
          </div>

          <div className="flex justify-between text-xs text-gray-500 mt-0.5 select-none">
            <span>{min}</span>
            <span>{max}</span>
          </div>
        </div>

        {showValue && (
          <div className="min-w-[3.5rem] text-right text-sm px-3 py-1 bg-gray-950 dark:bg-gray-800 border border-gray-700 rounded-sm">
            {Number.isFinite(value) ? value : ''}
          </div>
        )}
      </div>
    </div>
  );
};
