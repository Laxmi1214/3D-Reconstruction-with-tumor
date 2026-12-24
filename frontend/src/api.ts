import axios from 'axios';
import type {
  AnnotationResponse,
  ClassifyResponse,
  HealthResponse,
  ReconstructResponse,
  RegionPx,
  SegmentResponse,
} from './types';

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:8000'
).replace(/\/$/, '');

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: 120000,
});

export function toAbsoluteUrl(relativePath: string | null | undefined): string | null {
  if (!relativePath) return null;
  if (relativePath.startsWith('http://') || relativePath.startsWith('https://')) {
    return relativePath;
  }
  return `${API_BASE_URL}${relativePath}`;
}

export async function checkHealth(): Promise<HealthResponse> {
  const { data } = await client.get<HealthResponse>('/health');
  return data;
}

export async function classifyXray(file: File): Promise<ClassifyResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('include_gradcam', 'true');
  const { data } = await client.post<ClassifyResponse>('/classify', form);
  return data;
}

export async function segmentXray(
  params: {
    file?: File;
    fileId?: string;
    method?: 'otsu' | 'adaptive' | 'manual';
    manualThreshold?: number;
    minContourArea?: number;
    useClahe?: boolean;
  },
): Promise<SegmentResponse> {
  const form = new FormData();
  if (params.fileId) {
    form.append('file_id', params.fileId);
  } else if (params.file) {
    form.append('file', params.file);
  }
  form.append('method', params.method ?? 'otsu');
  form.append('manual_threshold', String(params.manualThreshold ?? 127));
  form.append('min_contour_area', String(params.minContourArea ?? 150));
  form.append('use_clahe', String(params.useClahe ?? true));
  const { data } = await client.post<SegmentResponse>('/segment', form);
  return data;
}

export async function saveManualAnnotation(
  fileId: string,
  region: RegionPx,
  label = 'suspected_region',
  note = '',
): Promise<AnnotationResponse> {
  const form = new FormData();
  form.append('file_id', fileId);
  form.append('x', String(Math.round(region.x)));
  form.append('y', String(Math.round(region.y)));
  form.append('width', String(Math.round(region.width)));
  form.append('height', String(Math.round(region.height)));
  form.append('label', label);
  form.append('note', note);
  const { data } = await client.post<AnnotationResponse>('/annotations', form);
  return data;
}

export async function reconstructBone(params: {
  file?: File;
  fileId?: string;
  depthScale?: number;
  maxGridSize?: number;
  smoothIterations?: number;
  exportFormat?: 'glb' | 'obj';
  region?: RegionPx | null;
  simulateDeformation?: boolean;
}): Promise<ReconstructResponse> {
  const form = new FormData();
  if (params.fileId) {
    form.append('file_id', params.fileId);
  } else if (params.file) {
    form.append('file', params.file);
  }
  form.append('depth_scale', String(params.depthScale ?? 0.068));
  form.append('max_grid_size', String(params.maxGridSize ?? 260));
  form.append('smooth_iterations', String(params.smoothIterations ?? 2));
  form.append('export_format', params.exportFormat ?? 'glb');
  form.append('use_manual_annotation', 'true');
  form.append('auto_highlight', 'true');
  form.append('simulate_deformation', String(params.simulateDeformation ?? false));
  if (params.region) {
    form.append('highlight_x', String(Math.round(params.region.x)));
    form.append('highlight_y', String(Math.round(params.region.y)));
    form.append('highlight_width', String(Math.round(params.region.width)));
    form.append('highlight_height', String(Math.round(params.region.height)));
  }
  const { data } = await client.post<ReconstructResponse>('/reconstruct', form);
  return data;
}
