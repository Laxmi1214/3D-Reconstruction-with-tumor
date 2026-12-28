import axios from 'axios';

export type UserRole = 'radiologist' | 'doctor' | 'patient';

export interface AuthUser {
  id: string;
  name: string;
  email: string;
  role: UserRole;
  createdAt?: string;
}

export interface CaseSummary {
  id: string;
  patientId: string;
  radiologistId: string;
  assignedDoctorId: string | null;
  fileId: string;
  originalFilename: string | null;
  originalUrl: string;
  highlightedOverlayUrl: string | null;
  gradcamOverlayUrl: string | null;
  segmentedUrl: string | null;
  depthMapUrl: string | null;
  glbUrl: string | null;
  objUrl: string | null;
  classification: 'normal' | 'abnormal';
  abnormalityScore: number;
  highlightSource: string | null;
  lengthMm: number | null;
  widthMm: number | null;
  breadthEstMm: number | null;
  areaMm2: number | null;
  createdAt: string;
  patient: AuthUser | null;
  radiologist: AuthUser | null;
  assignedDoctor: AuthUser | null;
  reportStatus?: 'draft' | 'shared' | null;
}

export interface RadiologistReportRecord {
  id: string;
  caseId: string;
  radiologistId: string;
  structuredFindingsJson: Record<string, unknown> | null;
  llmNarrativeReport: string | null;
  radiologistNotes: string | null;
  status: 'draft' | 'shared';
  createdAt: string;
  updatedAt: string;
  radiologist?: AuthUser | null;
}

export interface DoctorSuggestionRecord {
  id: string;
  caseId: string;
  doctorId: string;
  suggestionText: string;
  recommendedNextSteps: string | null;
  createdAt: string;
  updatedAt: string;
  doctor?: AuthUser | null;
}

export interface CaseDetailResponse {
  case: CaseSummary;
  radiologistReport: RadiologistReportRecord | null;
  doctorSuggestions: DoctorSuggestionRecord[];
}

export const AUTH_API_BASE_URL = (
  import.meta.env.VITE_AUTH_API_URL || 'http://localhost:4000'
).replace(/\/$/, '');

const TOKEN_STORAGE_KEY = 'bone_viz_auth_token';

export function getStoredToken(): string | null {
  return localStorage.getItem(TOKEN_STORAGE_KEY);
}

export function setStoredToken(token: string | null): void {
  if (token) {
    localStorage.setItem(TOKEN_STORAGE_KEY, token);
  } else {
    localStorage.removeItem(TOKEN_STORAGE_KEY);
  }
}

const authClient = axios.create({
  baseURL: AUTH_API_BASE_URL,
  timeout: 60000,
});

authClient.interceptors.request.use((config) => {
  const token = getStoredToken();
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

export async function registerUser(payload: {
  name: string;
  email: string;
  password: string;
  confirmPassword: string;
  role: UserRole;
}): Promise<{ token: string; user: AuthUser }> {
  const { data } = await authClient.post<{ token: string; user: AuthUser }>(
    '/api/auth/register',
    payload,
  );
  setStoredToken(data.token);
  return data;
}

export async function loginUser(payload: {
  email: string;
  password: string;
}): Promise<{ token: string; user: AuthUser }> {
  const { data } = await authClient.post<{ token: string; user: AuthUser }>(
    '/api/auth/login',
    payload,
  );
  setStoredToken(data.token);
  return data;
}

export async function fetchMe(): Promise<AuthUser> {
  const { data } = await authClient.get<{ user: AuthUser }>('/api/auth/me');
  return data.user;
}

export async function fetchDirectoryUsers(role: UserRole): Promise<AuthUser[]> {
  const { data } = await authClient.get<{ users: AuthUser[] }>('/api/users', {
    params: { role },
  });
  return data.users;
}

export async function createCaseRecord(payload: {
  patientId: string;
  assignedDoctorId?: string | null;
  fileId: string;
  originalFilename?: string | null;
  originalUrl: string;
  highlightedOverlayUrl?: string | null;
  gradcamOverlayUrl?: string | null;
  segmentedUrl?: string | null;
  depthMapUrl?: string | null;
  glbUrl?: string | null;
  objUrl?: string | null;
  classification: 'normal' | 'abnormal';
  abnormalityScore: number;
  highlightSource?: string | null;
  lengthMm?: number | null;
  widthMm?: number | null;
  breadthEstMm?: number | null;
  areaMm2?: number | null;
}): Promise<CaseSummary> {
  const { data } = await authClient.post<{ case: CaseSummary }>('/api/cases', payload);
  return data.case;
}

export async function fetchCases(): Promise<CaseSummary[]> {
  const { data } = await authClient.get<{ cases: CaseSummary[] }>('/api/cases');
  return data.cases;
}

export async function fetchCaseDetail(caseId: string): Promise<CaseDetailResponse> {
  const { data } = await authClient.get<CaseDetailResponse>(`/api/cases/${caseId}`);
  return data;
}

export async function updateCaseHighlight(
  caseId: string,
  payload: {
    highlightedOverlayUrl?: string | null;
    glbUrl?: string | null;
    objUrl?: string | null;
    highlightSource?: string | null;
    lengthMm?: number | null;
    widthMm?: number | null;
    breadthEstMm?: number | null;
    areaMm2?: number | null;
  },
): Promise<CaseSummary> {
  const { data } = await authClient.patch<{ case: CaseSummary }>(
    `/api/cases/${caseId}/highlight`,
    payload,
  );
  return data.case;
}

export async function generateGroqReport(
  caseId: string,
  radiologistNotes?: string,
  autoSaveAs: 'draft' | 'shared' = 'draft',
): Promise<{
  model: string;
  llmNarrativeReport: string;
  report: RadiologistReportRecord;
}> {
  const { data } = await authClient.post<{
    model: string;
    llmNarrativeReport: string;
    report: RadiologistReportRecord;
  }>(`/api/cases/${caseId}/generate-report`, {
    radiologistNotes: radiologistNotes || null,
    autoSaveAs,
  });
  return data;
}

export async function saveRadiologistReport(
  caseId: string,
  payload: {
    llmNarrativeReport?: string | null;
    radiologistNotes?: string | null;
    status: 'draft' | 'shared';
  },
): Promise<RadiologistReportRecord> {
  const { data } = await authClient.post<{ report: RadiologistReportRecord }>(
    `/api/cases/${caseId}/radiologist-report`,
    payload,
  );
  return data.report;
}

export async function addDoctorSuggestion(
  caseId: string,
  payload: {
    suggestionText: string;
    recommendedNextSteps?: string | null;
  },
): Promise<DoctorSuggestionRecord> {
  const { data } = await authClient.post<{ suggestion: DoctorSuggestionRecord }>(
    `/api/cases/${caseId}/doctor-suggestions`,
    payload,
  );
  return data.suggestion;
}
