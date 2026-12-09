import React from 'react';

const FORBIDDEN_PATH_KEYS = new Set(['__proto__', 'constructor', 'prototype']);

/**
 * Updates a deeply nested value in an object using a string path
 * @param obj The object to update
 * @param value The new value to set
 * @param path String path to the property (e.g. 'config.process[0].model.name_or_path')
 * @returns A new object with the updated value
 */
export function setNestedValue<T, V>(obj: T, value: V, path?: string): T {
  if (!path) {
    return value as unknown as T;
  }

  const pathArray: Array<string | number> = [];
  const re = /([^[.\]]+)|\[(\d+)\]/g;
  let m: RegExpExecArray | null;

  while ((m = re.exec(path)) !== null) {
    if (m[1] !== undefined) {
      if (FORBIDDEN_PATH_KEYS.has(m[1])) {
        throw new Error(`Invalid property key: ${m[1]}`);
      }
      pathArray.push(m[1]);
    } else {
      pathArray.push(Number(m[2]));
    }
  }

  if (pathArray.length === 0) {
    return value as unknown as T;
  }

  const result: any = Array.isArray(obj)
    ? [...obj]
    : typeof pathArray[0] === 'number'
      ? []
      : obj && typeof obj === 'object'
        ? { ...obj }
        : {};

  let current: any = result;
  for (let i = 0; i < pathArray.length - 1; i++) {
    const key = pathArray[i];
    const nextKey = pathArray[i + 1];

    if (typeof key === 'number') {
      if (!Array.isArray(current)) {
        throw new Error(`Cannot access index ${key} of non-array`);
      }
      const existing = current[key];
      if (existing == null || typeof existing !== 'object') {
        current[key] = typeof nextKey === 'number' ? [] : {};
      } else if (typeof nextKey === 'number' && !Array.isArray(existing)) {
        current[key] = [];
      } else if (Array.isArray(existing)) {
        current[key] = [...existing];
      } else {
        current[key] = { ...existing };
      }
    } else {
      const existing = current[key];
      if (existing == null || typeof existing !== 'object') {
        current[key] = typeof nextKey === 'number' ? [] : {};
      } else if (typeof nextKey === 'number' && !Array.isArray(existing)) {
        current[key] = [];
      } else {
        current[key] = Array.isArray(existing) ? [...existing] : { ...existing };
      }
    }

    current = current[key];
  }

  const finalKey = pathArray[pathArray.length - 1];
  if (typeof finalKey === 'number' && !Array.isArray(current)) {
    throw new Error(`Cannot access index ${finalKey} of non-array`);
  }
  if (value === undefined) {
    delete current[finalKey];
  } else {
    current[finalKey] = value;
  }

  return result;
}

/**
 * Custom hook for managing a complex state object with string path updates
 * @param initialState The initial state object
 * @returns [state, setValue] tuple
 */
export function useNestedState<T>(initialState: T): [T, (value: any, path?: string) => void] {
  const [state, setState] = React.useState<T>(initialState);

  const setValue = React.useCallback((value: any, path?: string) => {
    if (path === undefined) {
      setState(prevState => (typeof value === 'function' ? value(prevState) : value));
      return;
    }
    setState(prevState => setNestedValue(prevState, value, path));
  }, []);

  return [state, setValue];
}
