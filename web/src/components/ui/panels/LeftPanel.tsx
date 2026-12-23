import { Fragment, memo, useState } from 'react';
import { useGrid, useSearchedZip, useSelectedCell, useSelectedCellMeta, useMetroAggregates } from '../../../state/grid';
import { sensorMapUrl } from '../../../api/client';
import { useSensorsStore } from '../../../state/sensors';
import { useViewStore } from '../../../state/view';
import {
  AQI_COLOR,
  AQI_LABEL,
  classifyPm25,
  confidenceLabel,
  LOW_CONFIDENCE_THRESHOLD,
} from '../../../world/aqi';
import {
  GUIDANCE_SOURCE_URL,
  GUIDANCE_SOURCE_LABEL,
} from '../../../world/healthGuidance';

// Locked at 280px — ZipSearch left offset (left-[296px]) and any future top
// chrome math depend on this. Update CONTRACT if changed.
export const PANEL_WIDTH_PX = 280;

function SectionHeader({ children }: { children: string }) {
  return (
    <div className="font-mono uppercase text-[10px] tracking-wider text-stone-400 mb-2">
      {children}
    </div>
  );
}

function formatReason(raw: string): string {
  if (raw === 'saturated_raw') return 'Saturated';
  return raw;
}

// Diagnostic-only section: renders only when the backend has quarantined
// at least one sensor upstream. React.memo + a primitive-reference selector
// keeps cell/zip interactions from re-rendering this subtree.
const FilteredSensorsSection = memo(function FilteredSensorsSection() {
  const filtered = useSensorsStore((s) => s.filtered);
  const [expanded, setExpanded] = useState(false);

  if (filtered.length === 0) return null;

  return (
    <div className="mb-4">
      <button
        type="button"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
        className="w-full text-left flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-stone-400 hover:text-stone-200 transition-colors"
      >
        <span>⚠ Filtered sensors · {filtered.length}</span>
        <span aria-hidden>{expanded ? '−' : '+'}</span>
      </button>
      {expanded && (
        <div className="mt-2 font-mono text-[10px] text-stone-300">
          <div className="grid grid-cols-[1fr_auto_auto] gap-x-3 gap-y-1">
            <div className="uppercase text-stone-500">Name</div>
            <div className="uppercase text-stone-500 text-right">Raw µg/m³</div>
            <div className="uppercase text-stone-500">Reason</div>
            {filtered.map((s) => (
              <Fragment key={s.sensor_id}>
                <div className="truncate" title={s.name}>{s.name}</div>
                <div className="text-right tabular-nums">{s.pm25_raw.toFixed(1)}</div>
                <div className="text-stone-400">{formatReason(s.reason)}</div>
              </Fragment>
            ))}
          </div>
        </div>
      )}
    </div>
  );
});

export function LeftPanel() {
  const view = useViewStore((s) => s.view);
  const cell = useSelectedCell();
  const meta = useSelectedCellMeta();
  const searchedZip = useSearchedZip();
  const metro = useMetroAggregates();
  const status = useGrid((s) => s.status);

  // Route Lab replaces the panel's content with route-specific chrome
  // (RouteLabPanel mounts in the same screen position from App.tsx).
  if (view === 'route') return null;

  const hasCell = cell !== null;
  const category = hasCell ? classifyPm25(cell.pm25Mean) : metro?.category ?? null;

  const resolvedZip = meta?.zip ?? null;
  const mapZip = searchedZip ?? (hasCell ? resolvedZip : null);
  const sensorLink = mapZip && /^\d{5}$/.test(mapZip)
    ? sensorMapUrl + '#' + mapZip
    : sensorMapUrl;
  const metaStatus = meta?.metaStatus;

  let zipLabel: string;
  if (!hasCell) {
    zipLabel = 'METRO MEDIAN';
  } else if (metaStatus === 'loading') {
    zipLabel = `CELL ${cell.row}·${cell.col} · ZIP —`;
  } else if (resolvedZip) {
    zipLabel = `CELL ${cell.row}·${cell.col} · ZIP ${resolvedZip}`;
  } else {
    zipLabel = `CELL ${cell.row}·${cell.col} · ZIP UNAVAILABLE`;
  }

  const pm25 = hasCell ? cell.pm25Mean : metro?.pm25Mean ?? 0;
  const conf = hasCell ? cell.confidenceMin : metro?.confidenceMean ?? 0;
  const isLowConf = hasCell && cell.confidenceMin < LOW_CONFIDENCE_THRESHOLD;

  return (
    <aside
      style={{ width: `${PANEL_WIDTH_PX}px` }}
      className={[
        'scrollable-panel',
        'fixed top-0 left-0 bottom-0 z-10',
        'pointer-events-auto',
        'bg-ink-900/85 backdrop-blur-sm',
        'border-r border-hairline',
        'p-5 overflow-y-auto',
      ].join(' ')}
    >
      {/* Section 1 — Header */}
      <div className="border-b border-hairline pb-4 mb-4">
        <div className="font-display text-[22px] leading-none text-stone-100">AERIA</div>
        <div className="font-mono uppercase text-[10px] tracking-wider text-stone-500 mt-1">
          DFW · PM₂.₅ Atlas
        </div>
        <a
          className="mt-4 flex items-center justify-between rounded-sm border border-gold/50 px-3 py-2.5 text-[13px] font-medium text-gold hover:bg-gold/10 focus-visible:outline-gold"
          href={sensorLink}
        >
          Open 2D sensor map <span aria-hidden="true">→</span>
        </a>
      </div>

      {/* Section 2 — Status header */}
      <div className="mb-5">
        <div className="font-mono uppercase text-[10px] tracking-wider text-stone-500">
          {zipLabel}
        </div>

        {category && (
          <div className="mt-1.5 flex items-center gap-2">
            <span
              aria-hidden="true"
              className="inline-block h-2 w-2 rounded-full"
              style={{ backgroundColor: AQI_COLOR[category] }}
            />
            <span className="font-mono uppercase text-[11px] tracking-wider text-stone-300">
              {AQI_LABEL[category]}
            </span>
          </div>
        )}

        <div className="mt-2 flex items-baseline gap-1.5">
          <span className="font-display text-[32px] leading-none text-stone-100">
            {status === 'ready' ? pm25.toFixed(1) : '—'}
          </span>
          <span className="font-mono normal-case text-[10px] tracking-wider text-stone-500">
            µG/M³
          </span>
        </div>

        {isLowConf && (
          <div className="font-mono text-[9px] uppercase text-stone-500 mt-1">
            · LOW CONFIDENCE · MAY BE UNRELIABLE
          </div>
        )}

        {!hasCell ? (
          <div className="mt-2 font-sans text-[11px] text-stone-500 leading-snug">
            Click a cell or search a ZIP for a local estimate.
          </div>
        ) : (
          <div className="mt-2 font-mono text-[10px] uppercase tracking-wider text-stone-500">
            Modeled PM₂.₅ · {confidenceLabel(conf)} confidence
          </div>
        )}
      </div>

      <div className="mb-5 text-[13px] leading-relaxed text-stone-300">
        <SectionHeader>About this estimate</SectionHeader>
        The 3D view models fine particles only. It excludes ozone and may miss
        local spikes. The 2D map shows individual readings and coverage.
        <a
          href="https://www.airnow.gov/?city=Dallas&state=TX&country=USA"
          target="_blank"
          rel="noopener noreferrer"
          className="mt-3 block text-gold underline underline-offset-4"
        >
          Official AQI and alerts on AirNow ↗
        </a>
      </div>

      {/* Section 5 — Cell breakdown (cell-selected state only) */}
      {hasCell && (
        <div className="mb-4">
          <SectionHeader>Cell breakdown</SectionHeader>
          <dl className="text-[10px] font-mono uppercase">
            <div className="flex justify-between py-1">
              <dt className="text-stone-500">PM₂.₅ Max</dt>
              <dd className="text-stone-200">{cell.pm25Max.toFixed(1)} <span className="normal-case">µG/M³</span></dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-stone-500">Confidence</dt>
              <dd className="text-stone-200">{confidenceLabel(cell.confidenceMin).toUpperCase()}</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-stone-500">Latitude</dt>
              <dd className="text-stone-200">{cell.centerLat.toFixed(3)}</dd>
            </div>
            <div className="flex justify-between py-1">
              <dt className="text-stone-500">Longitude</dt>
              <dd className="text-stone-200">{cell.centerLon.toFixed(3)}</dd>
            </div>
          </dl>
        </div>
      )}

      {/* Section 6 — Filtered sensors (renders only when non-empty) */}
      <FilteredSensorsSection />

      {/* Section 7 — Source / footer */}
      <div className="border-t border-hairline pt-3 mt-4">
        <div className="font-mono text-[9px] tracking-wider text-stone-500">
          Source:{' '}
          <a
            href={GUIDANCE_SOURCE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="hover:underline"
          >
            {GUIDANCE_SOURCE_LABEL}
          </a>
        </div>
      </div>
    </aside>
  );
}
