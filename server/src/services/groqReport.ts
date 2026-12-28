export interface StructuredScanFindings {
  classification: string;
  abnormality_score: number;
  highlight_source: string | null;
  highlighted_region_mm: {
    length_mm: number;
    width_mm: number;
    breadth_est_mm: number;
    area_mm2: number | null;
  } | null;
  radiologist_notes: string | null;
  measurement_disclaimer: string;
}

export interface GroqReportResult {
  structuredFindings: StructuredScanFindings;
  narrativeReport: string;
  model: string;
}

const GROQ_API_URL = 'https://api.groq.com/openai/v1/chat/completions';

const SYSTEM_PROMPT = `You are a medical documentation assistant helping a radiologist draft a clear, patient-friendly preliminary hand X-ray report from structured AI-assisted findings.

STRICT SAFETY RULES (MUST FOLLOW):
1. NEVER state a 100% confirmed diagnosis, confirmed tumor, or confirmed cancer.
2. ALWAYS use cautious, non-definitive language such as: "suggested", "may indicate", "appears consistent with", "suspected region", "recommended", and "further clinical correlation is advised".
3. Clearly state that any millimeter (mm) measurements are approximate estimates derived from a single 2D X-ray reference scale (NOT DICOM-calibrated or CT/MRI measurements).
4. Write in clean, warm, easy-to-read natural language so both doctors and patients can understand it.
5. Structure the report with these exact short headings:
   - Summary
   - Suggested Observations
   - Approximate Measurements (include only if measurements are provided)
   - Recommended Next Steps
   - Disclaimer (remind that this is an AI-assisted draft requiring licensed physician review and is not a definitive diagnosis).
6. Keep the report concise (around 150–250 words). Do not invent findings not present in the input JSON.`;

export async function generateGroqRadiologyReport(
  findings: StructuredScanFindings,
): Promise<GroqReportResult> {
  const apiKey = process.env.GROQ_API_KEY?.trim();
  if (!apiKey || apiKey === 'gsk_replace_with_your_groq_key') {
    throw new Error(
      'GROQ_API_KEY is not configured. Add your real Groq API key to server/.env and restart the server.',
    );
  }

  const model = process.env.GROQ_MODEL?.trim() || 'llama-3.3-70b-versatile';

  const userPrompt = [
    'Please draft a preliminary natural-language radiology report using ONLY the structured findings below:',
    '',
    JSON.stringify(findings, null, 2),
  ].join('\n');

  const response = await fetch(GROQ_API_URL, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${apiKey}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      model,
      temperature: 0.3,
      max_tokens: 650,
      messages: [
        { role: 'system', content: SYSTEM_PROMPT },
        { role: 'user', content: userPrompt },
      ],
    }),
  });

  if (!response.ok) {
    const errorText = await response.text().catch(() => '');
    throw new Error(`Groq API error (${response.status}): ${errorText || response.statusText}`);
  }

  const payload = (await response.json()) as {
    choices?: Array<{ message?: { content?: string } }>;
    model?: string;
  };

  const narrative = payload.choices?.[0]?.message?.content?.trim();
  if (!narrative) {
    throw new Error('Groq API returned an empty report.');
  }

  return {
    structuredFindings: findings,
    narrativeReport: narrative,
    model: payload.model || model,
  };
}
