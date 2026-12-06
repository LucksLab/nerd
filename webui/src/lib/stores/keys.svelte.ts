/** Page-level key handlers (A to accept, ←/→ for siblings, N for next), set by the open page. */
export const keys = $state({
  accept: null as null | (() => void),
  prev: null as null | (() => void),
  next: null as null | (() => void),
  nextUp: null as null | (() => void),
});
