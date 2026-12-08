export interface TcPoint { t: number; y: number; treated: boolean; name: string; uses: string; out?: boolean }
import type { TimecoursePayload } from "../../api/types";
/** One fit in a multi-site time course: its payload, label, colour, and the points it was fitted to at a site. */
export interface TcFit { p: TimecoursePayload; label: string; color: string; pointsAt: (site: number) => TcPoint[] }
