/** What the page puts in the right panel's "This result" section. */
import type { Snippet } from "svelte";
export const panel = $state({ details: null as Snippet | null });
