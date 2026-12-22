import { useRef, useState } from 'react';
import type { PointerEvent } from 'react';
import type { RegionPx } from '../types';

interface XrayRegionSelectorProps {
  imageUrl: string;
  selection: RegionPx | null;
  onSelectionChange: (region: RegionPx | null) => void;
  interactive: boolean;
}

export function XrayRegionSelector({
  imageUrl,
  selection,
  onSelectionChange,
  interactive,
}: XrayRegionSelectorProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);
  const [naturalSize, setNaturalSize] = useState<{ w: number; h: number } | null>(null);
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);
  const [draft, setDraft] = useState<RegionPx | null>(null);

  const clientToNatural = (e: PointerEvent<HTMLDivElement>) => {
    const img = imgRef.current;
    if (!img || !naturalSize) return null;
    const rect = img.getBoundingClientRect();
    const clampedX = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
    const clampedY = Math.max(0, Math.min(rect.height, e.clientY - rect.top));
    const scaleX = naturalSize.w / rect.width;
    const scaleY = naturalSize.h / rect.height;
    return {
      x: Math.round(clampedX * scaleX),
      y: Math.round(clampedY * scaleY),
    };
  };

  const handlePointerDown = (e: PointerEvent<HTMLDivElement>) => {
    if (!interactive) return;
    const pt = clientToNatural(e);
    if (!pt) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setDragStart(pt);
    setDraft({ x: pt.x, y: pt.y, width: 1, height: 1 });
  };

  const handlePointerMove = (e: PointerEvent<HTMLDivElement>) => {
    if (!interactive || !dragStart) return;
    const pt = clientToNatural(e);
    if (!pt) return;
    const x = Math.min(dragStart.x, pt.x);
    const y = Math.min(dragStart.y, pt.y);
    const width = Math.abs(pt.x - dragStart.x);
    const height = Math.abs(pt.y - dragStart.y);
    setDraft({ x, y, width, height });
  };

  const handlePointerUp = () => {
    if (!interactive || !dragStart) return;
    setDragStart(null);
    if (draft && draft.width >= 10 && draft.height >= 10) {
      onSelectionChange(draft);
    }
    setDraft(null);
  };

  const activeBox = draft ?? selection;

  return (
    <div className="flex flex-col items-center">
      <div
        className={`relative inline-block overflow-hidden rounded-lg border border-slate-700 bg-black select-none ${
          interactive ? 'cursor-crosshair' : 'cursor-default'
        }`}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      >
        <img
          ref={imgRef}
          src={imageUrl}
          alt="Hand X-ray"
          draggable={false}
          onLoad={(e) => {
            const el = e.currentTarget;
            setNaturalSize({ w: el.naturalWidth, h: el.naturalHeight });
          }}
          className="block max-h-[380px] w-auto max-w-full object-contain"
        />

        {activeBox && naturalSize && (
          <div
            className="pointer-events-none absolute border-2 border-amber-400 bg-amber-400/15"
            style={{
              left: `${(activeBox.x / naturalSize.w) * 100}%`,
              top: `${(activeBox.y / naturalSize.h) * 100}%`,
              width: `${(activeBox.width / naturalSize.w) * 100}%`,
              height: `${(activeBox.height / naturalSize.h) * 100}%`,
            }}
          >
            <span className="absolute -top-5 left-0 whitespace-nowrap rounded bg-amber-400 px-1.5 py-0.5 text-[10px] font-semibold text-slate-950">
              Manual Selection
            </span>
          </div>
        )}
      </div>

      {interactive && (
        <p className="mt-2 text-center text-[11px] text-slate-400">
          Click and drag directly on the X-ray to select a suspected region
        </p>
      )}
    </div>
  );
}
