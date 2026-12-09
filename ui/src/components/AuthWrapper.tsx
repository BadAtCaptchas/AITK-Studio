'use client';

import { useState, useEffect, useRef } from 'react';
import { apiClient, authRequiredState, isAuthorizedState } from '@/utils/api';
import { LEGACY_AUTH_STORAGE_KEY } from '@/utils/authConstants';

interface AuthWrapperProps {
  authRequired: boolean;
  children: React.ReactNode | React.ReactNode[];
}

function readLegacyAuthToken(): string | null {
  try {
    return window.localStorage.getItem(LEGACY_AUTH_STORAGE_KEY);
  } catch {
    return null;
  }
}

function clearLegacyAuthToken() {
  try {
    window.localStorage.removeItem(LEGACY_AUTH_STORAGE_KEY);
  } catch {
    // Ignore restricted WebView / private mode storage errors.
  }
}

function authErrorMessage(error: unknown): string {
  const status =
    error && typeof error === 'object' && 'response' in error
      ? (error as { response?: { status?: number } }).response?.status
      : undefined;
  if (status === 401 || status === 403) {
    return 'Invalid token. Please try again.';
  }
  return 'Could not reach authentication server. Check that the server is running and try again.';
}

export default function AuthWrapper({ authRequired, children }: AuthWrapperProps) {
  const [token, setToken] = useState('');
  const [isAuthorizedGlobal, setIsAuthorized] = isAuthorizedState.use();
  const [isLoading, setIsLoading] = useState(authRequired);
  const [error, setError] = useState('');
  const inputRef = useRef<HTMLInputElement>(null);

  const isAuthorized = authRequired ? isAuthorizedGlobal : true;

  useEffect(() => {
    authRequiredState.set(authRequired);
    let canceled = false;

    const initializeAuth = async () => {
      if (!authRequired) {
        clearLegacyAuthToken();
        setIsAuthorized(true);
        setIsLoading(false);
        return;
      }

      setIsLoading(true);
      try {
        const response = await apiClient.get('/api/auth');
        if (response.data?.isAuthenticated && !canceled) {
          clearLegacyAuthToken();
          setIsAuthorized(true);
          return;
        }
      } catch (err) {
        const legacyToken = readLegacyAuthToken();
        clearLegacyAuthToken();
        if (legacyToken) {
          try {
            const response = await apiClient.post('/api/auth', { token: legacyToken });
            if (response.data?.isAuthenticated && !canceled) {
              setIsAuthorized(true);
              return;
            }
          } catch {
            // The login form below handles invalid or expired credentials.
          }
        } else if (!canceled) {
          const status =
            err && typeof err === 'object' && 'response' in err
              ? (err as { response?: { status?: number } }).response?.status
              : undefined;
          if (status !== 401 && status !== 403) {
            setError(authErrorMessage(err));
          }
        }
      } finally {
        if (!canceled) setIsLoading(false);
      }

      if (!canceled) setIsAuthorized(false);
    };

    void initializeAuth();
    return () => {
      canceled = true;
    };
  }, [authRequired, setIsAuthorized]);

  // auto focus on input when not authorized
  useEffect(() => {
    if (isAuthorized) {
      return;
    }
    const timer = window.setTimeout(() => {
      if (inputRef.current) {
        inputRef.current.focus();
      }
    }, 100);
    return () => window.clearTimeout(timer);
  }, [isAuthorized]);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError('');

    if (!token.trim()) {
      setError('Please enter your token');
      return;
    }

    setIsLoading(true);
    try {
      const response = await apiClient.post('/api/auth', { token });
      if (response.data?.isAuthenticated) {
        clearLegacyAuthToken();
        setToken('');
        setIsAuthorized(true);
        return;
      }
      setError('Invalid token. Please try again.');
    } catch (err) {
      setIsAuthorized(false);
      setError(authErrorMessage(err));
    } finally {
      setIsLoading(false);
    }
  };

  if (isAuthorized) {
    return <>{children}</>;
  }

  return (
    <div className="flex min-h-screen bg-gray-900 text-gray-100 absolute top-0 left-0 right-0 bottom-0 scroll-auto">
      {/* Left side - decorative or brand area */}
      <div className="hidden lg:flex lg:w-1/2 bg-gray-800 flex-col justify-center items-center p-12">
        <div className="mb-4">
          <div className="flex items-center justify-center">
            <img src="/aitk-studio-logo-light.png" alt="AITK Studio" className="w-auto h-24 inline" />
          </div>
        </div>
        <h1 className="text-4xl mb-6 text-center leading-tight">
          AITK Studio
        </h1>
      </div>

      {/* Right side - login form */}
      <div className="w-full lg:w-1/2 flex flex-col justify-center items-center p-8 sm:p-12">
        <div className="w-full max-w-md">
          <div className="lg:hidden flex justify-center mb-4">
            <div className="flex items-center justify-center">
              <img src="/aitk-studio-logo-light.png" alt="AITK Studio" className="w-auto h-24 inline" />
            </div>
          </div>

          <h2 className="text-3xl text-center mb-2 lg:hidden leading-tight">
            AITK Studio
          </h2>

          <form onSubmit={handleSubmit} className="space-y-6">
            <div>
              <label htmlFor="token" className="block text-sm font-medium text-gray-400 mb-2">
                Password
              </label>
              <input
                id="token"
                name="token"
                type="password"
                autoComplete="off"
                required
                value={token}
                ref={inputRef}
                onChange={e => setToken(e.target.value)}
                className="w-full px-4 py-3 rounded-lg bg-gray-800 border border-gray-700 focus:border-brand-500 focus:ring-2 focus:ring-brand-500 focus:ring-opacity-50 text-gray-100 transition duration-200"
                placeholder="Enter your password"
              />
              <div className='text-gray-500 text-xs mt-2'>
                The password is configured with the environment variable AI_TOOLKIT_AUTH.
              </div>
            </div>

            {error && (
              <div className="p-3 bg-red-900/50 border border-red-800 rounded-lg text-red-200 text-sm">{error}</div>
            )}

            <button
              type="submit"
              disabled={isLoading}
              className="w-full py-3 px-4 bg-brand-500 hover:bg-brand-400 rounded-lg text-[var(--brand-ink)] font-medium focus:outline-none focus:ring-2 focus:ring-brand-500 focus:ring-opacity-50 transition duration-200 flex items-center justify-center"
            >
              {isLoading ? (
                <svg
                  className="animate-spin h-5 w-5 text-white"
                  xmlns="http://www.w3.org/2000/svg"
                  fill="none"
                  viewBox="0 0 24 24"
                >
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                  <path
                    className="opacity-75"
                    fill="currentColor"
                    d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"
                  ></path>
                </svg>
              ) : (
                'Check Password'
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
