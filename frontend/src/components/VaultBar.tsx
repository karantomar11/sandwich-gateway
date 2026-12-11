import { useRef, useState } from "react";
import { FileText, Loader2, Lock, Upload } from "lucide-react";
import type { UploadedDoc } from "../types";

interface VaultBarProps {
  docs: UploadedDoc[];
  uploading: boolean;
  onUploadFiles: (files: FileList) => void;
}

export function VaultBar({ docs, uploading, onUploadFiles }: VaultBarProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      onUploadFiles(e.dataTransfer.files);
    }
  };

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={handleDrop}
      className={`shrink-0 border-b border-zinc-800 px-3.5 py-2 transition-colors ${
        dragging ? "bg-emerald-500/10 border-emerald-500/40" : "bg-zinc-900/60"
      }`}
    >
      <div className="flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 min-w-0 flex-wrap">
          <button
            type="button"
            disabled={uploading}
            onClick={() => inputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-md border border-zinc-700 bg-zinc-900 hover:bg-zinc-800 px-2.5 py-1 text-[11px] font-medium text-zinc-200 transition-colors disabled:opacity-50"
          >
            {uploading ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-emerald-400" />
            ) : (
              <Upload className="w-3.5 h-3.5 text-emerald-400" />
            )}
            <span>{uploading ? "Indexing Locally..." : "Drop or Upload PDF / TXT / MD"}</span>
          </button>

          <input
            ref={inputRef}
            type="file"
            accept=".pdf,.txt,.md"
            multiple
            className="hidden"
            onChange={(e) => {
              if (e.target.files && e.target.files.length > 0) {
                onUploadFiles(e.target.files);
                e.target.value = "";
              }
            }}
          />

          {docs.length === 0 ? (
            <span className="text-[11px] text-zinc-500">
              Local Vault empty — documents stay 100% in laptop RAM
            </span>
          ) : (
            docs.map((doc) => (
              <span
                key={`${doc.filename}-${doc.chunks_indexed}`}
                className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-300"
              >
                <Lock className="w-3 h-3 shrink-0 text-emerald-400" />
                <FileText className="w-3 h-3 shrink-0 text-emerald-400/80" />
                <span className="font-medium truncate max-w-[180px]">{doc.filename}</span>
                <span className="text-emerald-400/80 font-mono text-[10px]">
                  ({doc.total_local_tokens.toLocaleString()} local tokens • 0 bytes to cloud)
                </span>
              </span>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
