export type Sample = {
  sample_id: string;
  source_split: string;
  width: number;
  height: number;
  foreground_coverage: number;
  rgb_nir_aligned_by_dimensions: boolean;
};

export const apiBase = process.env.NEXT_PUBLIC_API_URL ?? "/api/research";

export async function loadSamples(signal?: AbortSignal): Promise<Sample[]> {
  const response = await fetch(`${apiBase}/samples?page=1&page_size=24`, {
    signal,
  });
  if (!response.ok) throw new Error(`Research API returned ${response.status}`);
  const result = (await response.json()) as { items: Sample[] };
  return result.items;
}

export function imageUrl(sampleId: string, channel: "rgb" | "nir" | "mask") {
  return `${apiBase}/samples/${encodeURIComponent(sampleId)}/assets/${channel}`;
}
