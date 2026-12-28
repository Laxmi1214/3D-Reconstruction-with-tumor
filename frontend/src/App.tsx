import { useCallback, useEffect, useState } from 'react';
import type { ChangeEvent } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Crosshair,
  FileImage,
  FolderOpen,
  Loader2,
  LogOut,
  Save,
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
import {
  createCaseRecord,
  fetchCaseDetail,
  fetchCases,
  fetchDirectoryUsers,
  fetchMe,
  getStoredToken,
  setStoredToken,
  updateCaseHighlight,
} from './authApi';
import type {
  AuthUser,
  CaseDetailResponse,
  CaseSummary,
  DoctorSuggestionRecord,
  RadiologistReportRecord,
} from './authApi';
import { AuthScreen } from './components/AuthScreen';
import { BoneViewer3D } from './components/BoneViewer3D';
import { RoleReportsPanel } from './components/RoleReportsPanel';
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
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authChecking, setAuthChecking] = useState(true);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendOffline, setBackendOffline] = useState(false);

  // RBAC directory & saved cases
  const [patients, setPatients] = useState<AuthUser[]>([]);
  const [doctors, setDoctors] = useState<AuthUser[]>([]);
  const [selectedPatientId, setSelectedPatientId] = useState('');
  const [selectedDoctorId, setSelectedDoctorId] = useState('');
  const [savedCases, setSavedCases] = useState<CaseSummary[]>([]);
  const [activeCaseDetail, setActiveCaseDetail] = useState<CaseDetailResponse | null>(null);

  // Active scan state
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

  const refreshCasesAndDirectory = useCallback(async (user: AuthUser) => {
    try {
      const list = await fetchCases();
      setSavedCases(list);

      if (user.role === 'radiologist') {
        const [patList, docList] = await Promise.all([
          fetchDirectoryUsers('patient'),
          fetchDirectoryUsers('doctor'),
        ]);
        setPatients(patList);
        setDoctors(docList);
        if (patList.length > 0) {
          setSelectedPatientId((prev) => prev || patList[0].id);
        }
      }

      // Auto-open the most recent case for Doctor / Patient on login
      if (user.role !== 'radiologist' && list.length > 0) {
        const detail = await fetchCaseDetail(list[0].id);
        setActiveCaseDetail(detail);
        if (detail.case.highlightedOverlayUrl) {
          setActiveTab('highlighted');
        }
      }
    } catch {
      setErrorMsg('Could not load cases from auth/database server (port 4000).');
    }
  }, []);

  useEffect(() => {
    void loadHealth();
  }, [loadHealth]);

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setAuthChecking(false);
      return;
    }
    fetchMe()
      .then((user) => {
        setAuthUser(user);
        return refreshCasesAndDirectory(user);
      })
      .catch(() => {
        setStoredToken(null);
        setAuthUser(null);
      })
      .finally(() => setAuthChecking(false));
  }, [refreshCasesAndDirectory]);

  useEffect(() => {
    return () => {
      if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    };
  }, [localPreviewUrl]);

  const handleAuthenticated = (user: AuthUser) => {
    setAuthUser(user);
    setErrorMsg(null);
    setInfoMsg(null);
    setActiveCaseDetail(null);
    setClassifyResult(null);
    setSegmentResult(null);
    setReconstructResult(null);
    void refreshCasesAndDirectory(user);
  };

  const handleLogout = () => {
    setStoredToken(null);
    setAuthUser(null);
    setSavedCases([]);
    setActiveCaseDetail(null);
    setClassifyResult(null);
    setSegmentResult(null);
    setReconstructResult(null);
    setSelectedFile(null);
    setManualRegion(null);
  };

  const handleSelectSavedCase = async (caseId: string) => {
    setErrorMsg(null);
    setInfoMsg(null);
    setManualRegion(null);
    setSelectedFile(null);
    setClassifyResult(null);
    setSegmentResult(null);
    setReconstructResult(null);
    try {
      const detail = await fetchCaseDetail(caseId);
      setActiveCaseDetail(detail);
      setShowHighlight(true);
      setActiveTab(detail.case.highlightedOverlayUrl ? 'highlighted' : 'original');
    } catch {
      setErrorMsg('Failed to load selected case.');
    }
  };

  const handleFileSelect = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (localPreviewUrl) URL.revokeObjectURL(localPreviewUrl);
    setSelectedFile(file);
    setLocalPreviewUrl(URL.createObjectURL(file));

    setActiveCaseDetail(null);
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

      // Save automatically to Supabase if a patient is selected
      if (authUser?.role === 'radiologist' && selectedPatientId) {
        setBusyStep('Saving scan case to database...');
        const m = rec.highlight_info.measurements;
        const created = await createCaseRecord({
          patientId: selectedPatientId,
          assignedDoctorId: selectedDoctorId || null,
          fileId: cls.file_id,
          originalFilename: selectedFile.name,
          originalUrl: cls.original_url,
          highlightedOverlayUrl: rec.highlight_info.highlighted_overlay_url ?? null,
          gradcamOverlayUrl: cls.gradcam_overlay_url ?? null,
          segmentedUrl: seg.segmented_image_url,
          depthMapUrl: rec.depth_map_url,
          glbUrl: rec.glb_url,
          objUrl: rec.obj_url,
          classification: cls.classification,
          abnormalityScore: cls.abnormality_score,
          highlightSource: rec.highlight_info.source,
          lengthMm: m?.length_mm ?? null,
          widthMm: m?.width_mm ?? null,
          breadthEstMm: m?.breadth_est_mm ?? null,
          areaMm2: m?.area_mm2 ?? null,
        });
        const detail = await fetchCaseDetail(created.id);
        setActiveCaseDetail(detail);
        setSavedCases(await fetchCases());
      }

      if (rec.highlight_info.highlighted && rec.highlight_info.highlighted_overlay_url) {
        setActiveTab('highlighted');
        const m = rec.highlight_info.measurements;
        setInfoMsg(
          m
            ? `Analysis complete & saved. Highlighted region — Length: ${m.length_mm} mm, Width: ${m.width_mm} mm, Est. Breadth: ~${m.breadth_est_mm} mm.`
            : 'Analysis complete & saved. Auto-highlighted suspected region shown in color.',
        );
      } else {
        setInfoMsg('Analysis complete & saved. You can rotate the 2.5D model or draw a region manually.');
      }
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string; error?: string } }; message?: string })
          ?.response?.data?.detail ||
        (err as { response?: { data?: { error?: string } } })?.response?.data?.error ||
        (err as { message?: string })?.message ||
        'Request failed. Confirm FastAPI (8000) and Auth Server (4000) are running.';
      setErrorMsg(msg);
    } finally {
      setBusyStep(null);
    }
  };

  const handleSaveCurrentAnalysisAsCase = async () => {
    if (!classifyResult || !reconstructResult || !selectedPatientId) return;
    setErrorMsg(null);
    setInfoMsg(null);
    setBusyStep('Saving scan case to database...');
    try {
      const m = reconstructResult.highlight_info.measurements;
      const created = await createCaseRecord({
        patientId: selectedPatientId,
        assignedDoctorId: selectedDoctorId || null,
        fileId: classifyResult.file_id,
        originalFilename: selectedFile?.name ?? classifyResult.filename,
        originalUrl: classifyResult.original_url,
        highlightedOverlayUrl: reconstructResult.highlight_info.highlighted_overlay_url ?? null,
        gradcamOverlayUrl: classifyResult.gradcam_overlay_url ?? null,
        segmentedUrl: segmentResult?.segmented_image_url ?? null,
        depthMapUrl: reconstructResult.depth_map_url,
        glbUrl: reconstructResult.glb_url,
        objUrl: reconstructResult.obj_url,
        classification: classifyResult.classification,
        abnormalityScore: classifyResult.abnormality_score,
        highlightSource: reconstructResult.highlight_info.source,
        lengthMm: m?.length_mm ?? null,
        widthMm: m?.width_mm ?? null,
        breadthEstMm: m?.breadth_est_mm ?? null,
        areaMm2: m?.area_mm2 ?? null,
      });
      const detail = await fetchCaseDetail(created.id);
      setActiveCaseDetail(detail);
      setSavedCases(await fetchCases());
      setInfoMsg('Case saved to Supabase. You can now generate the Groq LLM report below.');
    } catch {
      setErrorMsg('Failed to save case to database.');
    } finally {
      setBusyStep(null);
    }
  };

  const handleApplyManualHighlight = async () => {
    if (!manualRegion || !authUser || authUser.role === 'patient') return;
    const activeFileId =
      activeCaseDetail?.case.fileId ?? segmentResult?.file_id ?? classifyResult?.file_id;
    if (!activeFileId) {
      setErrorMsg('Please run analysis or select a saved case first.');
      return;
    }

    setErrorMsg(null);
    setInfoMsg(null);
    try {
      setBusyStep('Saving manual region & updating 2.5D highlight...');
      await saveManualAnnotation(
        activeFileId,
        manualRegion,
        'suspected_region',
        `${authUser.role} manual selection`,
      );
      const rec = await reconstructBone({
        fileId: activeFileId,
        region: manualRegion,
        simulateDeformation,
        exportFormat: 'glb',
      });
      setReconstructResult(rec);
      setShowHighlight(true);

      if (activeCaseDetail) {
        const m = rec.highlight_info.measurements;
        const updatedCase = await updateCaseHighlight(activeCaseDetail.case.id, {
          highlightedOverlayUrl: rec.highlight_info.highlighted_overlay_url ?? null,
          glbUrl: rec.glb_url,
          objUrl: rec.obj_url,
          highlightSource: rec.highlight_info.source,
          lengthMm: m?.length_mm ?? null,
          widthMm: m?.width_mm ?? null,
          breadthEstMm: m?.breadth_est_mm ?? null,
          areaMm2: m?.area_mm2 ?? null,
        });
        setActiveCaseDetail({
          ...activeCaseDetail,
          case: { ...activeCaseDetail.case, ...updatedCase },
        });
      }

      if (rec.highlight_info.highlighted_overlay_url) {
        setActiveTab('highlighted');
      }
      const m = rec.highlight_info.measurements;
      setInfoMsg(
        rec.highlight_info.highlighted && m
          ? `Highlighted ${rec.highlight_info.highlighted_vertex_count} vertices — Length: ${m.length_mm} mm, Width: ${m.width_mm} mm, Est. Breadth: ~${m.breadth_est_mm} mm.`
          : 'No bone vertices fell inside the selected box. Try drawing over a bone region.',
      );
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { detail?: string; error?: string } }; message?: string })
          ?.response?.data?.detail ||
        (err as { message?: string })?.message ||
        'Failed to apply manual highlight.';
      setErrorMsg(msg);
    } finally {
      setBusyStep(null);
    }
  };

  const handleReportUpdated = (report: RadiologistReportRecord) => {
    setActiveCaseDetail((prev) =>
      prev
        ? {
            ...prev,
            radiologistReport: {
              ...report,
              radiologist: prev.radiologistReport?.radiologist ?? authUser,
            },
          }
        : prev,
    );
    setSavedCases((prev) =>
      prev.map((c) => (c.id === report.caseId ? { ...c, reportStatus: report.status } : c)),
    );
  };

  const handleSuggestionAdded = (suggestion: DoctorSuggestionRecord) => {
    setActiveCaseDetail((prev) =>
      prev
        ? { ...prev, doctorSuggestions: [suggestion, ...prev.doctorSuggestions] }
        : prev,
    );
  };

  if (authChecking) {
    return (
      <div className="flex min-h-screen items-center justify-center bg-[#0b1120] text-slate-300">
        <Loader2 className="mr-2 h-5 w-5 animate-spin text-sky-400" />
        <span className="text-sm">Loading session...</span>
      </div>
    );
  }

  if (!authUser) {
    return <AuthScreen onAuthenticated={handleAuthenticated} />;
  }

  // Unified display values (live analysis OR selected saved case from Supabase)
  const canEditHighlight = authUser.role === 'radiologist' || authUser.role === 'doctor';
  const activeCase = activeCaseDetail?.case ?? null;

  const displayClassification =
    classifyResult?.classification ?? activeCase?.classification ?? null;
  const displayScore =
    classifyResult?.abnormality_score ?? activeCase?.abnormalityScore ?? null;
  const isAbnormal = displayClassification === 'abnormal';
  const scorePct = displayScore !== null ? Math.round(displayScore * 1000) / 10 : 0;

  const originalDisplayUrl =
    toAbsoluteUrl(classifyResult?.original_url ?? activeCase?.originalUrl) ?? localPreviewUrl;
  const gradcamUrl = toAbsoluteUrl(
    classifyResult?.gradcam_overlay_url ?? activeCase?.gradcamOverlayUrl,
  );
  const depthMapUrl = toAbsoluteUrl(reconstructResult?.depth_map_url ?? activeCase?.depthMapUrl);

  const highlightCacheKey = reconstructResult
    ? `${reconstructResult.highlight_info.highlighted_vertex_count}-${reconstructResult.highlight_info.region_px?.x ?? 0}-${reconstructResult.highlight_info.region_px?.y ?? 0}`
    : `${activeCase?.id ?? ''}-${activeCase?.lengthMm ?? ''}-${activeCase?.highlightSource ?? ''}`;

  const rawHighlightedUrl =
    reconstructResult?.highlight_info.highlighted_overlay_url ??
    activeCase?.highlightedOverlayUrl ??
    null;
  const highlightedOverlayUrl = rawHighlightedUrl
    ? `${toAbsoluteUrl(rawHighlightedUrl)}?v=${highlightCacheKey}`
    : null;

  const rawGlbUrl = reconstructResult?.glb_url ?? activeCase?.glbUrl ?? null;
  const modelGlbUrl = rawGlbUrl ? `${toAbsoluteUrl(rawGlbUrl)}?v=${highlightCacheKey}` : null;
  const modelObjUrl = toAbsoluteUrl(reconstructResult?.obj_url ?? activeCase?.objUrl);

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
    : toAbsoluteUrl(activeCase?.segmentedUrl);

  const measurements =
    reconstructResult?.highlight_info.measurements ??
    (activeCase &&
    activeCase.lengthMm !== null &&
    activeCase.widthMm !== null &&
    activeCase.breadthEstMm !== null
      ? {
          length_mm: activeCase.lengthMm,
          width_mm: activeCase.widthMm,
          breadth_est_mm: activeCase.breadthEstMm,
          area_mm2: activeCase.areaMm2 ?? 0,
          length_px: 0,
          width_px: 0,
          breadth_est_px: 0,
          area_px2: 0,
          mm_per_px: 0,
          unit: 'mm',
        }
      : null);

  const highlightSource =
    reconstructResult?.highlight_info.source ?? activeCase?.highlightSource ?? null;
  const hasHighlight = Boolean(
    reconstructResult?.highlight_info.highlighted ||
      (activeCase?.highlightedOverlayUrl && activeCase?.lengthMm !== null),
  );

  const roleBadgeStyle =
    authUser.role === 'radiologist'
      ? 'border-sky-500/40 bg-sky-500/15 text-sky-200'
      : authUser.role === 'doctor'
        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
        : 'border-violet-500/40 bg-violet-500/15 text-violet-200';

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

          <div className="flex flex-wrap items-center gap-2">
            <span className={`rounded-full border px-2.5 py-1 text-[11px] font-semibold uppercase ${roleBadgeStyle}`}>
              {authUser.role}
            </span>
            <span className="hidden text-xs text-slate-300 sm:inline">{authUser.name}</span>

            <button
              type="button"
              onClick={() => void loadHealth()}
              className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                backendOffline
                  ? 'border-rose-500/40 bg-rose-500/10 text-rose-300'
                  : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  backendOffline ? 'bg-rose-400' : 'bg-emerald-400'
                }`}
              />
              {backendOffline ? 'AI Offline' : health?.model_loaded ? 'ViT-Base v3' : 'Loading...'}
            </button>

            <button
              type="button"
              onClick={handleLogout}
              className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-800 px-3 py-1 text-xs text-slate-200 hover:bg-slate-700"
            >
              <LogOut className="h-3.5 w-3.5" />
              Logout
            </button>
          </div>
        </div>
      </header>

      <main className="mx-auto grid max-w-[1440px] grid-cols-1 gap-5 px-5 py-5 lg:grid-cols-12">
        {/* Left Sidebar */}
        <aside className="flex flex-col gap-4 lg:col-span-3">
          {/* Radiologist-only Upload & Assign card */}
          {authUser.role === 'radiologist' && (
            <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
                <Upload className="h-3.5 w-3.5 text-sky-400" />
                1. Upload &amp; Assign Scan
              </h2>

              <div className="mb-2.5 space-y-2">
                <select
                  value={selectedPatientId}
                  onChange={(e) => setSelectedPatientId(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="">Select Patient...</option>
                  {patients.map((p) => (
                    <option key={p.id} value={p.id}>
                      Patient: {p.name}
                    </option>
                  ))}
                </select>

                <select
                  value={selectedDoctorId}
                  onChange={(e) => setSelectedDoctorId(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 focus:border-sky-500 focus:outline-none"
                >
                  <option value="">Share with any Doctor (optional)</option>
                  {doctors.map((d) => (
                    <option key={d.id} value={d.id}>
                      Doctor: {d.name}
                    </option>
                  ))}
                </select>
              </div>

              <label className="flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed border-slate-600 bg-slate-950/60 px-4 py-4 text-center transition hover:border-sky-500/60 hover:bg-slate-900">
                <FileImage className="mb-1.5 h-5 w-5 text-slate-400" />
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
                className="mt-3 inline-flex w-full items-center justify-center gap-2 rounded-lg bg-sky-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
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

              {!activeCase && classifyResult && reconstructResult && selectedPatientId && (
                <button
                  type="button"
                  disabled={Boolean(busyStep)}
                  onClick={() => void handleSaveCurrentAnalysisAsCase()}
                  className="mt-2 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/25"
                >
                  <Save className="h-3.5 w-3.5" />
                  Save Case to Database
                </button>
              )}

              {busyStep && (
                <p className="mt-2 text-center text-[11px] text-sky-300">{busyStep}</p>
              )}
            </section>
          )}

          {/* Saved Cases list (all 3 roles) */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-2.5 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
              {authUser.role === 'patient' ? 'My Scans (View Only)' : 'Saved Cases'}
            </h2>
            {savedCases.length === 0 ? (
              <p className="text-[11px] text-slate-500">
                {authUser.role === 'radiologist'
                  ? 'Uploaded scans saved to Supabase will appear here.'
                  : 'No scans shared with your account yet.'}
              </p>
            ) : (
              <div className="max-h-[190px] space-y-1.5 overflow-y-auto pr-1">
                {savedCases.map((c) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => void handleSelectSavedCase(c.id)}
                    className={`w-full rounded-lg border px-2.5 py-2 text-left text-[11px] transition ${
                      activeCase?.id === c.id
                        ? 'border-sky-500/60 bg-sky-500/15 text-sky-100'
                        : 'border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-1">
                      <span className="truncate font-medium">
                        {c.originalFilename ?? c.fileId}
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                          c.classification === 'abnormal'
                            ? 'bg-rose-500/20 text-rose-300'
                            : 'bg-emerald-500/20 text-emerald-300'
                        }`}
                      >
                        {c.classification}
                      </span>
                    </div>
                    <p className="mt-0.5 truncate text-[10px] text-slate-500">
                      {c.patient?.name ?? 'Patient'} •{' '}
                      {new Date(c.createdAt).toLocaleDateString()}
                    </p>
                  </button>
                ))}
              </div>
            )}
          </section>

          {/* AI Classification card */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Activity className="h-3.5 w-3.5 text-sky-400" />
              AI Classification (MURA)
            </h2>

            {!displayClassification || displayScore === null ? (
              <p className="text-xs text-slate-500">
                {authUser.role === 'radiologist'
                  ? 'Run analysis or open a saved case.'
                  : 'Select a scan above to view AI results.'}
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
                    {displayClassification}
                  </span>
                  <span className="text-sm font-bold text-slate-100">
                    {displayScore.toFixed(2)}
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
                  Suggested AI screening result only — not a 100% confirmed diagnosis.
                </p>
              </div>
            )}
          </section>

          {/* Manual selection + measurements (Radiologist & Doctor editable; Patient read-only measurements) */}
          <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
            <h2 className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
              <Crosshair className="h-3.5 w-3.5 text-amber-400" />
              {canEditHighlight ? 'Region Highlight & Size' : 'Highlighted Region Size'}
            </h2>

            {canEditHighlight ? (
              <>
                <p className="text-[11px] text-slate-400">
                  Draw a box on the <span className="text-slate-200">Original</span> tab to
                  override the highlight manually.
                </p>

                {manualRegion && (
                  <div className="mt-2.5 rounded-lg border border-amber-500/30 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                    Box: ({manualRegion.x}, {manualRegion.y}) — {manualRegion.width}×
                    {manualRegion.height} px
                  </div>
                )}

                <label className="mt-2.5 flex items-center gap-2 text-[11px] text-slate-300">
                  <input
                    type="checkbox"
                    checked={simulateDeformation}
                    onChange={(e) => setSimulateDeformation(e.target.checked)}
                    className="rounded border-slate-600 bg-slate-950"
                  />
                  Simulate local bump (demo only)
                </label>

                <div className="mt-2.5 flex gap-2">
                  <button
                    type="button"
                    disabled={
                      !manualRegion || (!reconstructResult && !activeCase) || Boolean(busyStep)
                    }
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
              </>
            ) : (
              <p className="text-[11px] text-slate-400">
                View-only access. Approximate dimensions from your doctor/radiologist scan:
              </p>
            )}

            {measurements && hasHighlight && (
              <div className="mt-3 rounded-lg border border-rose-500/35 bg-rose-950/35 p-2.5">
                <div className="mb-2 flex items-center justify-between gap-1">
                  <p className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wide text-rose-200">
                    <span className="inline-block h-2 w-2 rounded-full bg-rose-500" />
                    Region Size (est.)
                  </p>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                      highlightSource === 'auto_attention_proposal'
                        ? 'bg-sky-500/20 text-sky-200'
                        : 'bg-amber-400/20 text-amber-200'
                    }`}
                  >
                    {highlightSource === 'auto_attention_proposal' ? 'Auto (AI)' : 'Manual'}
                  </span>
                </div>
                <div className="grid grid-cols-3 gap-1.5 text-center">
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Length</div>
                    <div className="text-xs font-bold text-slate-100">
                      {measurements.length_mm}{' '}
                      <span className="text-[10px] font-normal text-slate-400">mm</span>
                    </div>
                  </div>
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Width</div>
                    <div className="text-xs font-bold text-slate-100">
                      {measurements.width_mm}{' '}
                      <span className="text-[10px] font-normal text-slate-400">mm</span>
                    </div>
                  </div>
                  <div className="rounded bg-slate-950/80 px-1.5 py-1.5">
                    <div className="text-[10px] text-slate-400">Breadth</div>
                    <div className="text-xs font-bold text-slate-100">
                      ~{measurements.breadth_est_mm}{' '}
                      <span className="text-[10px] font-normal text-slate-400">mm</span>
                    </div>
                  </div>
                </div>
                <p className="mt-1.5 text-[10px] leading-snug text-slate-400">
                  Area: {measurements.area_mm2.toLocaleString()} mm² • Approx. mm (180 mm hand ref).
                </p>
              </div>
            )}
          </section>

          {/* Segmentation controls (commented out — uncomment when needed)
          ... kept removed from UI per earlier request ...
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

          {/* Shared 2D + 3D Bone Visualization (visible to all 3 roles) */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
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
                      interactive={canEditHighlight && Boolean(reconstructResult || activeCase)}
                    />
                  ) : (
                    <EmptyState
                      text={
                        authUser.role === 'radiologist'
                          ? 'Upload a hand X-ray image to begin.'
                          : 'Select a saved scan from the left panel.'
                      }
                    />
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
                            Length: <strong>{measurements.length_mm} mm</strong>
                          </span>
                          <span className="rounded-md border border-rose-500/35 bg-rose-500/15 px-2 py-0.5 text-rose-200">
                            Width: <strong>{measurements.width_mm} mm</strong>
                          </span>
                          <span className="rounded-md border border-rose-500/35 bg-rose-500/15 px-2 py-0.5 text-rose-200">
                            Breadth (est.): <strong>~{measurements.breadth_est_mm} mm</strong>
                          </span>
                        </div>
                      )}
                      {canEditHighlight && (
                        <button
                          type="button"
                          onClick={() => setActiveTab('original')}
                          className="mt-2.5 inline-flex items-center gap-1.5 rounded-lg border border-amber-400/50 bg-amber-400/15 px-3 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-400/25"
                        >
                          <Crosshair className="h-3 w-3" />
                          Refine Manually on Original X-ray
                        </button>
                      )}
                    </div>
                  ) : (
                    <EmptyState text="No highlighted region available yet." />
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
                      {segmentResult && (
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
                      )}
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
                hasHighlightData={hasHighlight}
                simulatedDeformation={Boolean(
                  reconstructResult?.highlight_info.simulated_deformation_applied,
                )}
                onToggleHighlight={() => setShowHighlight((h) => !h)}
                meshStats={reconstructResult?.mesh_stats ?? null}
              />
            </section>
          </div>

          {/* Role-Based Reports & Suggestions Panel */}
          <RoleReportsPanel
            role={authUser.role}
            caseDetail={activeCaseDetail}
            onReportUpdated={handleReportUpdated}
            onSuggestionAdded={handleSuggestionAdded}
          />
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
