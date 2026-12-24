export interface HealthResponse {
  status: string;
  version: string;
  phase: string;
  model_loaded: boolean;
  model_name: string | null;
  device: string;
  error?: string | null;
}

export interface ImageSize {
  width: number;
  height: number;
}

export interface ClassifyResponse {
  status: string;
  file_id: string;
  filename: string;
  image_size: ImageSize;
  original_url: string;
  classification: 'normal' | 'abnormal';
  abnormality_score: number;
  threshold: number;
  model_name: string;
  device: string;
  gradcam_heatmap_url: string | null;
  gradcam_overlay_url: string | null;
  gradcam_target_layer?: string;
  gradcam_note?: string;
  disclaimer?: string;
}

export interface SegmentResponse {
  status: string;
  file_id: string;
  filename: string;
  image_size: ImageSize;
  original_url: string;
  method: string;
  threshold_used: number | string;
  contours_kept: number;
  bone_coverage_percent: number;
  bone_mask_url: string;
  segmented_image_url: string;
  transparent_image_url: string;
  contour_overlay_url: string;
  limitations: string;
}

export interface RegionPx {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface AnnotationResponse {
  status: string;
  file_id: string;
  source: string;
  label: string;
  note: string;
  region_px: RegionPx;
  preview_url: string;
}

export interface RegionMeasurements {
  length_px: number;
  width_px: number;
  breadth_est_px: number;
  area_px2: number;
  length_mm: number;
  width_mm: number;
  breadth_est_mm: number;
  area_mm2: number;
  mm_per_px: number;
  unit: string;
  note?: string;
}

export interface ReconstructResponse {
  status: string;
  file_id: string;
  reconstruction_type: string;
  model_url: string;
  glb_url: string;
  obj_url: string;
  depth_map_url: string;
  original_url: string;
  bone_mask_url: string;
  mesh_stats: {
    vertex_count: number;
    face_count: number;
    depth_scale: number;
    max_distance_transform_px: number;
    smooth_iterations: number;
  };
  highlight_info: {
    highlighted: boolean;
    source: string | null;
    region_px: RegionPx | null;
    highlighted_vertex_count: number;
    simulated_deformation_applied: boolean;
    highlighted_overlay_url?: string | null;
    measurements?: RegionMeasurements | null;
    note?: string;
  };
  disclaimer: string;
}
