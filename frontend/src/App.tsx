import { useCallback, useEffect, useState } from 'react';
import type { ChangeEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  FileImage,
  // Layers,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';

import {
  checkHealth,
  classifyXray,
  reconstructBone,
  saveManualAnnotation,
  segmentXray,
  toAbsoluteUrl,
} from './api';
import { BoneViewer3D } from './components/BoneViewer3D';
import { XrayRegionSelector } from './components/XrayRegionSelector';
import type {
  ClassifyResponse,
  HealthResponse,
  ReconstructResponse,
  RegionPx,
  SegmentResponse,
} from './types';

type ViewTab = 'original' | 'highlighted' | 'gradcam' | 'segmented' | 'depth';
type SegVariant = 'segmented' | 'transparent' | 'contours' | 'mask';

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [localPreviewUrl, setLocalPreviewUrl] = useState<string | null>(null);

  const [activeTab, setActiveTab] = useState<ViewTab>('original');
  const [segMethod /* , setSegMethod */] = useState<'otsu' | 'adaptive' | 'manual'>('otsu');
  const [manualThreshold /* , setManualThreshold */] = useState(127);
  const [segVariant, setSegVariant] = useState<SegVariant>('segmented');

  const [classifyResult, setClassifyResult] = useState<ClassifyResponse | null>(null);
  const [segmentResult, setSegmentResult] = useState<SegmentResponse | null>(null);
  const [reconstructResult, setReconstructResult] = useState<ReconstructResponse | null>(null);

  const [manualRegion, setManualRegion] = useState<RegionPx | null>(null);
  const [showHighlight, setShowHighlight] = useState(true);
  const [simulateDeformation, setSimulateDeformation] = useState(false);

  const [busyStep, setBusyStep] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [infoMsg, setInfoMsg] = useState<string | null>(null);

  const loadHealth = useCallback(async () => {
    try {
      const data = await checkHealth();
      setHealth(data);
      setBackendOffline(false);
    } catch {
      setHealth(null);
      setBackendOffline(true);
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    };
  }, [localPreviewUrl]);

  const handleFileSelect = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setSelectedFile(file);
    setLocalPreviewUrl(URL.createObjectURL(file));

    // Reset previous analysis outputs
    setClassifyResult(null);
    setSegmentResult(null);
    setReconstructResult(null);
    setManualRegion(null);
    setErrorMsg(null);
    setInfoMsg(null);
    setActiveTab('original');
  };

  const handleRunFullAnalysis = async () => {
    if (!selectedFile) return;
    setErrorMsg(null);
    setInfoMsg(null);

    try {
      setBusyStep('Classifying X-ray & generating Grad-CAM...');
      const cls = await classifyXray(selectedFile);
      setClassifyResult(cls);

      setBusyStep('Segmenting visible bone regions...');
      const seg = await segmentXray({
        fileId: cls.file_id,
        method: segMethod,
        manualThreshold,
      });
      setSegmentResult(seg);

      setBusyStep('Generating approximate 2.5D bone mesh...');
      const rec = await reconstructBone({
        fileId: cls.file_id,
        region: manualRegion,
        simulateDeformation,
        exportFormat: 'glb',
      });
      setReconstructResult(rec);
      setShowHighlight(true);
      if (rec.highlight_info.highlighted && rec.highlight_info.highlighted_overlay_url) {
        setActiveTab('highlighted');
        const m = rec.highlight_info.measurements;
        setInfoMsg(
          m
            ? `Analysis complete. Auto-highlighted region — Length: ${m.length_px} px, Width: ${m.width_px} px, Est. Breadth: ~${m.breadth_est_px} px. You can adjust it manually on the Original tab.`
            : 'Analysis complete. Auto-highlighted suspected region shown in color.',
        );
      } else {
        setInfoMsg('Analysis complete. You can rotate the 2.5D model or draw a region on the Original X-ray.');
      }
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } }; message?: string })?.response?.data
          ?.detail ||
        (err as { message?: string })?.message ||
        'Request failed. Please confirm the FastAPI backend is running on port 8000.';
      setErrorMsg(msg);
    } finally {
      setBusyStep(null);
    }
  };

  const handleApplyManualHighlight = async () => {
    if (!manualRegion) return;
    const activeFileId = segmentResult?.file_id ?? classifyResult?.file_id;
    if (!activeFileId) {
      setErrorMsg('Please run analysis first before applying a manual highlight.');
      return;
    }

    setErrorMsg(null);
    setInfoMsg(null);
    try {
      setBusyStep('Saving manual region & updating 2.5D highlight...');
      await saveManualAnnotation(activeFileId, manualRegion, 'suspected_region', 'Doctor manual selection');
      const rec = await reconstructBone({
        fileId: activeFileId,
        region: manualRegion,
        simulateDeformation,
        exportFormat: 'glb',
      });
      setReconstructResult(rec);
      setShowHighlight(true);
      if (rec.highlight_info.highlighted_overlay_url) {
        setActiveTab('highlighted');
      }
      const m = rec.highlight_info.measurements;
      setInfoMsg(
        rec.highlight_info.highlighted && m
          ? `Highlighted ${rec.highlight_info.highlighted_vertex_count} vertices — Length: ${m.length_px} px, Width: ${m.width_px} px, Est. Breadth: ~${m.breadth_est_px} px.`
          : 'No bone vertices fell inside the selected box. Try drawing over a bone region.',
      );
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string } }; message?: string })?.response?.data
          ?.detail ||
        (err as { message?: string })?.message ||
        'Failed to apply manual highlight.';
      setErrorMsg(msg);
    } finally {
      setBusyStep(null);
    }
  };

  // const handleRerunSegmentation = async () => {
  //   const activeFileId = classifyResult?.file_id ?? segmentResult?.file_id;
  //   if (!selectedFile && !activeFileId) return;
  //   setErrorMsg(null);
  //   setInfoMsg(null);
  //   try {
  //     setBusyStep('Re-running bone segmentation...');
  //     const seg = await segmentXray({
  //       file: activeFileId ? undefined : selectedFile ?? undefined,
  //       fileId: activeFileId,
  //       method: segMethod,
  //       manualThreshold,
  //     });
  //     setSegmentResult(seg);
  //
  //     setBusyStep('Rebuilding approximate 2.5D bone mesh...');
  //     const rec = await reconstructBone({
  //       fileId: seg.file_id,
  //       region: manualRegion,
  //       simulateDeformation,
  //       exportFormat: 'glb',
  //     });
  //     setReconstructResult(rec);
  //     setActiveTab('segmented');
  //     setInfoMsg(`Segmentation updated (${seg.method}, coverage ${seg.bone_coverage_percent}%).`);
  //   } catch (err: unknown) {
  //     const msg =
  //       (err as { response?: { data?: { detail?: string } }; message?: string })?.response?.data
  //         ?.detail ||
  //       (err as { message?: string })?.message ||
  //       'Failed to re-run segmentation.';
  //     setErrorMsg(msg);
  //   } finally {
  //     setBusyStep(null);
  //   }
  // };

  const originalDisplayUrl = toAbsoluteUrl(classifyResult?.original_url) ?? localPreviewUrl;
  const gradcamUrl = toAbsoluteUrl(classifyResult?.gradcam_overlay_url);
  const highlightedOverlayUrl = reconstructResult?.highlight_info.highlighted_overlay_url
    ? `${toAbsoluteUrl(reconstructResult.highlight_info.highlighted_overlay_url)}?v=${reconstructResult.highlight_info.highlighted_vertex_count}-${reconstructResult.highlight_info.region_px?.x ?? 0}-${reconstructResult.highlight_info.region_px?.y ?? 0}`
    : null;
  const measurements = reconstructResult?.highlight_info.measurements ?? null;
  const depthMapUrl = toAbsoluteUrl(reconstructResult?.depth_map_url);
  const modelGlbUrl = reconstructResult
    ? `${toAbsoluteUrl(reconstructResult.glb_url)}?v=${reconstructResult.mesh_stats.vertex_count}-${reconstructResult.highlight_info.highlighted_vertex_count}-${reconstructResult.highlight_info.simulated_deformation_applied}`
    : null;
  const modelObjUrl = toAbsoluteUrl(reconstructResult?.obj_url);

  const segImageUrl = segmentResult
    ? toAbsoluteUrl(
        segVariant === 'transparent'
          ? segmentResult.transparent_image_url
          : segVariant === 'contours'
            ? segmentResult.contour_overlay_url
            : segVariant === 'mask'
              ? segmentResult.bone_mask_url
              : segmentResult.segmented_image_url,
      )
    : null;

  const isAbnormal = classifyResult?.classification === 'abnormal';
  const scorePct = classifyResult ? Math.round(classifyResult.abnormality_score * 1000) / 10 : 0;

  return (
    <div className="min-h-screen bg-[#0b1120] text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-950/80 backdrop-blur">
        <div className="mx-auto flex max-w-[1440px] flex-wrap items-center justify-between gap-3 px-5 py-3.5">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-100">
                AI Hand Bone Visualization Studio
              </h1>
              <p className="text-xs text-slate-400">
                2D X-ray → Classification • Grad-CAM • Segmentation • Approximate 2.5D Bones
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <span className="hidden rounded-full border border-amber-500/30 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 sm:inline-block">
              Demo Only • Not for Clinical Diagnosis
            </span>
            <button
              type="button"
              onClick={() => void loadHealth()}
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${
                backendOffline
                  ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                  : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendOffline ? 'bg-rose-400' : 'bg-emerald-400'
                }`}
              />
              {backendOffline
                ? 'Backend Offline'
                : health?.model_loaded
                  ? `API Online • ViT-Base v3 (${health.device.toUpperCase()})`
                  : 'API Online (Model Loading...)'}
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1440px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
        {/* Left Sidebar */}
        <aside className="flex flex-col gap-4 lg:col-span-3">
          {/* Upload card */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Upload className="h-3.5 w-3.5 text-sky-400" />
              1. Upload Hand X-ray
            </h2>

            <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-600 bg-slate-950/60 px-4 py-5 text-center transition hover:border-sky-500/60 hover:bg-slate-900">
              <FileImage className="mb-2 h-6 w-6 text-slate-400" />
              <span className="text-xs font-medium text-slate-200">
                {selectedFile ? selectedFile.name : 'Choose JPG, JPEG, or PNG'}
              </span>
              <span className="mt-0.5 text-[11px] text-slate-500">
                {selectedFile
                  ? `${(selectedFile.size / 1024).toFixed(1)} KB`
                  : 'Single hand radiograph'}
              </span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                onChange={handleFileSelect}
                className="sr-only"
              />
            </label>

            <button
              type="button"
              disabled={!selectedFile || Boolean(busyStep)}
              onClick={() => void handleRunFullAnalysis()}
              className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {busyStep ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Processing...
                </>
              ) : (
                <>
                  <Sparkles className="h-4 w-4" />
                  Analyze X-ray
                </>
              )}
            </button>

            {busyStep && (
              <p className="mt-2 text-center text-[11px] text-sky-300">{busyStep}</p>
            )}
          </section>

          {/* AI Classification card */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Activity className="h-3.5 w-3.5 text-sky-400" />
              2. AI Classification (MURA)
            </h2>

            {!classifyResult ? (
              <p className="text-xs text-slate-500">
                Run analysis to classify as normal or abnormal and generate the Grad-CAM overlay.
              </p>
            ) : (
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold uppercase ${
                      isAbnormal
                        ? 'bg-rose-500/20 text-rose-300 ring-1 ring-rose-500/40'
                        : 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40'
                    }`}
                  >
                    {isAbnormal ? (
                      <AlertTriangle className="h-3.5 w-3.5" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5" />
                    )}
                    {classifyResult.classification}
                  </span>
                  <span className="text-sm font-bold text-slate-100">
                    {classifyResult.abnormality_score.toFixed(2)}
                  </span>
                </div>

                <div>
                  <div className="mb-1 flex justify-between text-[11px] text-slate-400">
                    <span>Abnormality Score</span>
                    <span>{scorePct}%</span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full transition-all ${
                        isAbnormal ? 'bg-rose-500' : 'bg-emerald-500'
                      }`}
                      style={{ width: `${Math.min(100, Math.max(0, scorePct))}%` }}
                    />
                  </div>
                </div>

                <p className="rounded-lg bg-slate-950/70 p-2 text-[11px] leading-relaxed text-slate-400">
                  General musculoskeletal abnormality model (MURA v1.1). Does not specifically
                  identify tumors or confirm a diagnosis.
                </p>
              </div>
            )}
          </section>

          {/* Manual selection card */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Crosshair className="h-3.5 w-3.5 text-amber-400" />
              3. Manual Region Confirm
            </h2>

            <p className="text-[11px] text-slate-400">
              Draw a box on the <span className="text-slate-200">Original</span> tab to highlight
              the suspected area on the 2.5D bone mesh.
            </p>

            {manualRegion && (
              <div className="mt-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                Box: ({manualRegion.x}, {manualRegion.y}) — {manualRegion.width}×
                {manualRegion.height} px
              </div>
            )}

            <label className="mt-3 flex items-center gap-2 text-[11px] text-slate-300">
              <input
                type="checkbox"
                checked={simulateDeformation}
                onChange={(e) => setSimulateDeformation(e.target.checked)}
                className="rounded border-slate-600 bg-slate-950"
              />
              Simulate local bump (demo only)
            </label>

            <div className="mt-3 flex gap-2">
              <button
                type="button"
                disabled={!manualRegion || !reconstructResult || Boolean(busyStep)}
                onClick={() => void handleApplyManualHighlight()}
                className="flex-1 rounded-lg bg-amber-400 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-amber-300 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Highlight in 3D
              </button>
              <button
                type="button"
                disabled={!manualRegion || Boolean(busyStep)}
                onClick={() => setManualRegion(null)}
                className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
              >
                Clear
              </button>
            </div>

            {measurements && reconstructResult?.highlight_info.highlighted && (
              <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 p-2.5">
                <div className="mb-2 flex items-center justify-between gap-1">
                  <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-rose-200">
                    <span className="inline-block h-2 w-2 rounded-full bg-rose-500" />
                    Region Size (est.)
                  </p>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                      reconstructResult.highlight_info.source === 'auto_attention_proposal'
                        ? 'bg-sky-500/20 text-sky-200'
                        : 'bg-amber-400/20 text-amber-200'
                    }`}
                  >
                    {reconstructResult.highlight_info.source === 'auto_attention_proposal'
                      ? 'Auto (AI)'
                      : 'Manual'}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5 text-center">
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Length</div>
                    <div className="text-xs font-bold text-slate-100">
                      {measurements.length_px} <span className="text-[10px] font-normal text-slate-400">px</span>
                    </div>
                  </div>
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Width</div>
                    <div className="text-xs font-bold text-slate-100">
                      {measurements.width_px} <span className="text-[10px] font-normal text-slate-400">px</span>
                    </div>
                  </div>
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Breadth</div>
                    <div className="text-xs font-bold text-slate-100">
                      ~{measurements.breadth_est_px} <span className="text-[10px] font-normal text-slate-400">px</span>
                    </div>
                  </div>
                </div>
                <p className="mt-1.5 text-[10px] leading-snug text-slate-400">
                  Area: {measurements.area_px2.toLocaleString()} px² • Estimated from 2D mask &amp; 2.5D depth (not calibrated mm).
                </p>
              </div>
            )}
          </section>

          {/* Segmentation controls (commented out — uncomment when needed)
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Layers className="h-3.5 w-3.5 text-sky-400" />
              Segmentation Settings
            </h2>

            <div className="grid grid-cols-3 gap-1.5">
              {(['otsu', 'adaptive', 'manual'] as const).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setSegMethod(m)}
                  className={`rounded-md border px-2 py-1 text-[11px] font-medium capitalize transition ${
                    segMethod === m
                      ? 'border-sky-500/60 bg-sky-500/20 text-sky-200'
                      : 'border-slate-700 bg-slate-950 text-slate-400 hover:text-slate-200'
                  }`}
                >
                  {m}
                </button>
              ))}
            </div>

            {segMethod === 'manual' && (
              <div className="mt-2.5">
                <div className="flex justify-between text-[11px] text-slate-400">
                  <span>Threshold</span>
                  <span>{manualThreshold}</span>
                </div>
                <input
                  type="range"
                  min={20}
                  max={240}
                  value={manualThreshold}
                  onChange={(e) => setManualThreshold(Number(e.target.value))}
                  className="mt-1 w-full accent-sky-400"
                />
              </div>
            )}

            <button
              type="button"
              disabled={!selectedFile || Boolean(busyStep)}
              onClick={() => void handleRerunSegmentation()}
              className="mt-3 w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Re-run Segmentation & 2.5D Mesh
            </button>
          </section>
          */}
        </aside>

        {/* Main workspace */}
        <div className="flex flex-col gap-4 lg:col-span-9">
          {errorMsg && (
            <div className="rounded-xl border border-rose-500/40 bg-rose-950/60 px-4 py-2.5 text-xs text-rose-200">
              {errorMsg}
            </div>
          )}
          {infoMsg && !errorMsg && (
            <div className="rounded-xl border border-sky-500/30 bg-sky-950/40 px-4 py-2 text-xs text-sky-200">
              {infoMsg}
            </div>
          )}

          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
            {/* 2D Radiograph & Overlay Panel */}
            <section className="flex flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900/70 xl:col-span-5">
              <div className="flex flex-wrap gap-1 border-b border-slate-800 bg-slate-950/70 p-2">
                {(
                  [
                    { id: 'original', label: 'Original' },
                    { id: 'highlighted', label: 'Highlighted' },
                    { id: 'gradcam', label: 'Grad-CAM' },
                    { id: 'segmented', label: 'Segmented' },
                    { id: 'depth', label: 'Depth Map' },
                  ] as const
                ).map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setActiveTab(tab.id)}
                    className={`rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                      activeTab === tab.id
                        ? 'bg-sky-500/20 text-sky-200 ring-1 ring-sky-500/40'
                        : 'text-slate-400 hover:bg-slate-800 hover:text-slate-200'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              <div className="flex flex-1 flex-col items-center justify-center p-4">
                {activeTab === 'original' &&
                  (originalDisplayUrl ? (
                    <XrayRegionSelector
                      imageUrl={originalDisplayUrl}
                      selection={manualRegion}
                      onSelectionChange={setManualRegion}
                      interactive={Boolean(reconstructResult || classifyResult)}
                    />
                  ) : (
                    <EmptyState text="Upload a hand X-ray image to begin." />
                  ))}

                {activeTab === 'highlighted' &&
                  (highlightedOverlayUrl ? (
                    <div className="flex flex-col items-center">
                      <img
                        src={highlightedOverlayUrl}
                        alt="Color-Highlighted Abnormality Overlay"
                        className="max-h-[380px] w-auto max-w-full rounded-lg border border-rose-500/40 object-contain"
                      />
                      {measurements && (
                        <div className="mt-2.5 flex flex-wrap items-center justify-center gap-2 text-[11px]">
                          <span className="rounded-md border border-rose-500/35 bg-rose-500/15 px-2 py-0.5 text-rose-200">
                            Length: <strong>{measurements.length_px} px</strong>
                          </span>
                          <span className="rounded-md border border-rose-500/35 bg-rose-500/15 px-2 py-0.5 text-rose-200">
                            Width: <strong>{measurements.width_px} px</strong>
                          </span>
                          <span className="rounded-md border border-rose-500/35 bg-rose-500/15 px-2 py-0.5 text-rose-200">
                            Breadth (est.): <strong>~{measurements.breadth_est_px} px</strong>
                          </span>
                        </div>
                      )}
                      <p className="mt-1.5 max-w-xs text-center text-[10px] text-slate-400">
                        {reconstructResult?.highlight_info.source === 'auto_attention_proposal'
                          ? 'Auto-detected primary mass region from bone bulge & texture. '
                          : 'Color overlay covers only segmented bone/mass pixels inside your manual selection. '}
                        Breadth is estimated from the 2.5D depth profile (not DICOM-calibrated mm).
                      </p>
                      <button
                        type="button"
                        onClick={() => setActiveTab('original')}
                        className="mt-2.5 inline-flex items-center gap-1.5 rounded-lg border border-amber-400/50 bg-amber-400/15 px-3 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-400/25"
                      >
                        <Crosshair className="h-3 w-3" />
                        Refine Manually on Original X-ray
                      </button>
                    </div>
                  ) : (
                    <EmptyState text="Draw a box on the Original tab and click 'Highlight in 3D' to generate the color-coded overlay and dimensions." />
                  ))}

                {activeTab === 'gradcam' &&
                  (gradcamUrl ? (
                    <div className="flex flex-col items-center">
                      <img
                        src={gradcamUrl}
                        alt="Grad-CAM Overlay"
                        className="max-h-[380px] w-auto max-w-full rounded-lg border border-slate-700 object-contain"
                      />
                      <p className="mt-2 max-w-xs text-center text-[11px] text-slate-400">
                        Heatmap shows regions influencing the model prediction —{' '}
                        <span className="text-amber-300">not</span> a confirmed tumor location.
                      </p>
                    </div>
                  ) : (
                    <EmptyState text="Grad-CAM overlay will appear after analysis." />
                  ))}

                {activeTab === 'segmented' &&
                  (segImageUrl ? (
                    <div className="flex w-full flex-col items-center">
                      <div className="mb-2 flex gap-1">
                        {(['segmented', 'transparent', 'contours', 'mask'] as const).map((v) => (
                          <button
                            key={v}
                            type="button"
                            onClick={() => setSegVariant(v)}
                            className={`rounded px-2 py-0.5 text-[11px] capitalize ${
                              segVariant === v
                                ? 'bg-slate-700 text-slate-100'
                                : 'text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {v}
                          </button>
                        ))}
                      </div>
                      <div
                        className={`rounded-lg border border-slate-700 p-1 ${
                          segVariant === 'transparent'
                            ? 'bg-[radial-gradient(#334155_1px,transparent_1px)] [background-size:12px_12px] bg-slate-900'
                            : 'bg-black'
                        }`}
                      >
                        <img
                          src={segImageUrl}
                          alt="Segmented Bones"
                          className="max-h-[350px] w-auto max-w-full rounded object-contain"
                        />
                      </div>
                      {segmentResult && (
                        <p className="mt-2 text-center text-[11px] text-slate-400">
                          {segmentResult.contours_kept} contours •{' '}
                          {segmentResult.bone_coverage_percent}% bone coverage (
                          {segmentResult.method})
                        </p>
                      )}
                    </div>
                  ) : (
                    <EmptyState text="Segmented bone image will appear after analysis." />
                  ))}

                {activeTab === 'depth' &&
                  (depthMapUrl ? (
                    <div className="flex flex-col items-center">
                      <img
                        src={depthMapUrl}
                        alt="Estimated Depth Map"
                        className="max-h-[380px] w-auto max-w-full rounded-lg border border-slate-700 object-contain"
                      />
                      <p className="mt-2 max-w-xs text-center text-[11px] text-slate-400">
                        Approximate distance-transform depth profile derived from the 2D bone mask.
                      </p>
                    </div>
                  ) : (
                    <EmptyState text="Estimated depth map will appear after reconstruction." />
                  ))}
              </div>
            </section>

            {/* Interactive 3D Viewer Panel */}
            <section className="xl:col-span-7">
              <BoneViewer3D
                modelUrl={modelGlbUrl}
                objUrl={modelObjUrl}
                showHighlight={showHighlight}
                hasHighlightData={Boolean(reconstructResult?.highlight_info.highlighted)}
                simulatedDeformation={Boolean(
                  reconstructResult?.highlight_info.simulated_deformation_applied,
                )}
                onToggleHighlight={() => setShowHighlight((h) => !h)}
                meshStats={reconstructResult?.mesh_stats ?? null}
              />
            </section>
          </div>
        </div>
      </main>
    </div>
  );
}

function EmptyState({ text }: { text: string }) {
  return (
    <div className="flex min-h-[260px] items-center justify-center px-4 text-center text-xs text-slate-500">
      {text}
    </div>
  );
}
