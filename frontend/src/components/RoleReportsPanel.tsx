import { useEffect, useState } from 'react';
import { FileText, Loader2, Send, Sparkles, Stethoscope } from 'lucide-react';
import {
  addDoctorSuggestion,
  generateGroqReport,
  saveRadiologistReport,
} from '../authApi';
import type {
  CaseDetailResponse,
  DoctorSuggestionRecord,
  RadiologistReportRecord,
  UserRole,
} from '../authApi';

interface RoleReportsPanelProps {
  role: UserRole;
  caseDetail: CaseDetailResponse | null;
  onReportUpdated: (report: RadiologistReportRecord) => void;
  onSuggestionAdded: (suggestion: DoctorSuggestionRecord) => void;
}

export function RoleReportsPanel({
  role,
  caseDetail,
  onReportUpdated,
  onSuggestionAdded,
}: RoleReportsPanelProps) {
  const [radiologistNotes, setRadiologistNotes] = useState('');
  const [llmDraft, setLlmDraft] = useState('');
  const [reportBusy, setReportBusy] = useState<string | null>(null);
  const [reportMsg, setReportMsg] = useState<string | null>(null);
  const [reportErr, setReportErr] = useState<string | null>(null);

  const [suggestionText, setSuggestionText] = useState('');
  const [recommendedNextSteps, setRecommendedNextSteps] = useState('');
  const [suggestionBusy, setSuggestionBusy] = useState(false);
  const [suggestionMsg, setSuggestionMsg] = useState<string | null>(null);
  const [suggestionErr, setSuggestionErr] = useState<string | null>(null);

  useEffect(() => {
    setRadiologistNotes(caseDetail?.radiologistReport?.radiologistNotes ?? '');
    setLlmDraft(caseDetail?.radiologistReport?.llmNarrativeReport ?? '');
    setReportMsg(null);
    setReportErr(null);
    setSuggestionMsg(null);
    setSuggestionErr(null);
  }, [caseDetail?.case.id, caseDetail?.radiologistReport?.id]);

  if (!caseDetail) {
    return null;
  }

  const caseId = caseDetail.case.id;
  const savedReport = caseDetail.radiologistReport;
  const suggestions = caseDetail.doctorSuggestions;

  const handleGenerateGroq = async () => {
    setReportErr(null);
    setReportMsg(null);
    setReportBusy('Generating draft report via Groq LLM...');
    try {
      const res = await generateGroqReport(caseId, radiologistNotes, 'draft');
      setLlmDraft(res.llmNarrativeReport);
      onReportUpdated(res.report);
      setReportMsg(`Draft generated (${res.model}). Review wording and click Share Report.`);
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } }; message?: string })?.response?.data
          ?.error ||
        (err as { message?: string })?.message ||
        'Failed to generate LLM report.';
      setReportErr(msg);
    } finally {
      setReportBusy(null);
    }
  };

  const handleSaveReport = async (status: 'draft' | 'shared') => {
    setReportErr(null);
    setReportMsg(null);
    setReportBusy(status === 'shared' ? 'Sharing report...' : 'Saving draft...');
    try {
      const saved = await saveRadiologistReport(caseId, {
        llmNarrativeReport: llmDraft || null,
        radiologistNotes: radiologistNotes || null,
        status,
      });
      onReportUpdated(saved);
      setReportMsg(
        status === 'shared'
          ? 'Report shared with Doctor and Patient.'
          : 'Draft report saved.',
      );
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } }; message?: string })?.response?.data
          ?.error ||
        (err as { message?: string })?.message ||
        'Failed to save report.';
      setReportErr(msg);
    } finally {
      setReportBusy(null);
    }
  };

  const handleAddSuggestion = async () => {
    if (suggestionText.trim().length < 3) {
      setSuggestionErr('Please enter at least a short suggested observation.');
      return;
    }
    setSuggestionErr(null);
    setSuggestionMsg(null);
    setSuggestionBusy(true);
    try {
      const created = await addDoctorSuggestion(caseId, {
        suggestionText: suggestionText.trim(),
        recommendedNextSteps: recommendedNextSteps.trim() || null,
      });
      onSuggestionAdded(created);
      setSuggestionText('');
      setRecommendedNextSteps('');
      setSuggestionMsg('Suggestion saved and visible to Radiologist and Patient.');
    } catch (err: unknown) {
      const msg =
        (err as { response?: { data?: { error?: string } }; message?: string })?.response?.data
          ?.error ||
        (err as { message?: string })?.message ||
        'Failed to save suggestion.';
      setSuggestionErr(msg);
    } finally {
      setSuggestionBusy(false);
    }
  };

  return (
    <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      {/* Radiologist Report (Groq LLM + Notes) */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h3 className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
            <FileText className="h-4 w-4 text-sky-400" />
            Radiologist Report (LLM-Assisted)
          </h3>
          {savedReport && (
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                savedReport.status === 'shared'
                  ? 'bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/30'
                  : 'bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/30'
              }`}
            >
              {savedReport.status}
            </span>
          )}
        </div>

        <p className="mb-3 rounded-lg border border-amber-500/25 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
          Suggested &amp; recommended observations only — not a 100% confirmed diagnosis.
        </p>

        {role === 'radiologist' ? (
          <div className="space-y-3">
            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                Radiologist Notes (sent to Groq LLM)
              </label>
              <textarea
                rows={2}
                value={radiologistNotes}
                onChange={(e) => setRadiologistNotes(e.target.value)}
                placeholder="e.g., Prominent calcified region near index finger proximal phalanx; further clinical correlation recommended."
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
              />
            </div>

            <button
              type="button"
              disabled={Boolean(reportBusy)}
              onClick={() => void handleGenerateGroq()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {reportBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              )}
              Generate Natural-Language Report (Groq)
            </button>

            <div>
              <label className="mb-1 block text-[11px] font-medium text-slate-400">
                Preliminary Report (editable before sharing)
              </label>
              <textarea
                rows={7}
                value={llmDraft}
                onChange={(e) => setLlmDraft(e.target.value)}
                placeholder="Click 'Generate Natural-Language Report (Groq)' or write your suggested findings here..."
                className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2.5 text-xs leading-relaxed text-slate-100 placeholder-slate-500 focus:border-sky-500 focus:outline-none"
              />
            </div>

            <div className="flex flex-wrap gap-2">
              <button
                type="button"
                disabled={Boolean(reportBusy)}
                onClick={() => void handleSaveReport('draft')}
                className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
              >
                Save Draft
              </button>
              <button
                type="button"
                disabled={Boolean(reportBusy) || (!llmDraft.trim() && !radiologistNotes.trim())}
                onClick={() => void handleSaveReport('shared')}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-40"
              >
                <Send className="h-3.5 w-3.5" />
                Share Report
              </button>
            </div>

            {reportErr && <p className="text-[11px] text-rose-300">{reportErr}</p>}
            {reportMsg && <p className="text-[11px] text-emerald-300">{reportMsg}</p>}
          </div>
        ) : savedReport?.llmNarrativeReport || savedReport?.radiologistNotes ? (
          <div className="space-y-3 text-xs leading-relaxed text-slate-200">
            {savedReport.llmNarrativeReport && (
              <div className="whitespace-pre-wrap rounded-lg border border-slate-800 bg-slate-950/70 p-3">
                {savedReport.llmNarrativeReport}
              </div>
            )}
            {savedReport.radiologistNotes && (
              <div className="rounded-lg border border-slate-800 bg-slate-950/40 p-2.5 text-[11px] text-slate-300">
                <span className="font-semibold text-slate-400">Radiologist Notes: </span>
                {savedReport.radiologistNotes}
              </div>
            )}
            {savedReport.radiologist && (
              <p className="text-[10px] text-slate-500">
                Prepared by {savedReport.radiologist.name} • Updated{' '}
                {new Date(savedReport.updatedAt).toLocaleString()}
              </p>
            )}
          </div>
        ) : (
          <p className="text-xs text-slate-500">
            No shared radiologist report available for this scan yet.
          </p>
        )}
      </section>

      {/* Doctor Suggestions */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <h3 className="mb-3 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-300">
          <Stethoscope className="h-4 w-4 text-emerald-400" />
          Doctor Suggestions &amp; Recommendations
        </h3>

        {role === 'doctor' && (
          <div className="mb-4 space-y-2.5 rounded-lg border border-slate-800 bg-slate-950/50 p-3">
            <textarea
              rows={3}
              value={suggestionText}
              onChange={(e) => setSuggestionText(e.target.value)}
              placeholder="Add your suggested observations (avoid 100% definitive claims)..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 p-2 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <input
              type="text"
              value={recommendedNextSteps}
              onChange={(e) => setRecommendedNextSteps(e.target.value)}
              placeholder="Recommended next steps (e.g., orthogonal X-ray / MRI / orthopedic consult)"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 focus:border-emerald-500 focus:outline-none"
            />
            <button
              type="button"
              disabled={suggestionBusy}
              onClick={() => void handleAddSuggestion()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-500 px-3 py-1.5 text-xs font-semibold text-slate-950 hover:bg-emerald-400 disabled:opacity-40"
            >
              {suggestionBusy ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <Send className="h-3.5 w-3.5" />
              )}
              Add Suggestion
            </button>
            {suggestionErr && <p className="text-[11px] text-rose-300">{suggestionErr}</p>}
            {suggestionMsg && <p className="text-[11px] text-emerald-300">{suggestionMsg}</p>}
          </div>
        )}

        {suggestions.length === 0 ? (
          <p className="text-xs text-slate-500">No doctor suggestions added for this scan yet.</p>
        ) : (
          <div className="space-y-2.5">
            {suggestions.map((item) => (
              <article
                key={item.id}
                className="rounded-lg border border-slate-800 bg-slate-950/70 p-3 text-xs"
              >
                <p className="whitespace-pre-wrap text-slate-200">{item.suggestionText}</p>
                {item.recommendedNextSteps && (
                  <p className="mt-1.5 text-[11px] text-emerald-300">
                    <span className="font-semibold">Recommended next steps:</span>{' '}
                    {item.recommendedNextSteps}
                  </p>
                )}
                <p className="mt-1.5 text-[10px] text-slate-500">
                  {item.doctor?.name ?? 'Doctor'} •{' '}
                  {new Date(item.createdAt).toLocaleString()}
                </p>
              </article>
            ))}
          </div>
        )}
      </section>
    </div>
  );
}
