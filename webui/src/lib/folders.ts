/**
 * A folder dropped from Finder. The browser gives the page only its name, so
 * the server (on the same computer) finds folders of that name, most recently
 * used first.
 */
import type { Folder } from "./api/types";
import { api } from "./stores/session.svelte";

export async function droppedFolders(e: DragEvent): Promise<{ folders: Folder[]; error: string }> {
  e.preventDefault();
  const entry = e.dataTransfer?.items?.[0]?.webkitGetAsEntry?.();
  if (!entry) return { folders: [], error: "" };
  if (!entry.isDirectory) return { folders: [], error: "Drop a folder, not a file." };
  const folders = await api().findFolder(entry.name);
  return { folders, error: folders.length ? "" : `Couldn't find a folder named “${entry.name}” in your home folder. Use Choose… or type its path.` };
}
