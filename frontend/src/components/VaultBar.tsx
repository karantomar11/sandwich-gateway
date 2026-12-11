import { useRef, useState } from "react";
import { FileText, Loader2, Lock, Plus } from "lucide-react";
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
      className={`shrink-0 mx-4 mt-4 rounded-tile px-3 py-2.5 transition-colors ${
        dragging ? "bg-lime-pale outline-dashed outline-2 outline-forest/40" : "bg-mist"
      }`}
    >
      <div className="flex items-center gap-2 flex-wrap">
        <button
          type="button"
          disabled={uploading}
          onClick={() => inputRef.current?.click()}
          className="inline-flex items-center gap-1.5 rounded-full bg-lime px-3.5 py-1.5 text-[12.5px] font-semibold text-forest-deep transition-colors hover:bg-lime-deep disabled:opacity-60"
        >
          {uploading ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Plus className="w-3.5 h-3.5" />}
          <span>{uploading ? "Reading on this laptop…" : "Add documents"}</span>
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
          <span className="text-[12.5px] text-ink-soft">
            Drop a PDF, TXT or MD here. It is read in memory and never uploaded anywhere.
          </span>
        ) : (
          docs.map((doc) => (
            <span
              key={`${doc.filename}-${doc.chunks_indexed}`}
              className="inline-flex items-center gap-1.5 rounded-full border border-line bg-paper px-3 py-1.5 text-[12.5px] text-ink"
              title={`${doc.chunks_indexed} chunks indexed in memory`}
            >
              <FileText className="w-3.5 h-3.5 shrink-0 text-forest" />
              <span className="font-medium truncate max-w-[190px]">{doc.filename}</span>
              <span className="text-[11.5px] text-ink-faint">
                {doc.total_local_tokens.toLocaleString("en-US")} tokens
              </span>
              <Lock className="w-3 h-3 shrink-0 text-forest" />
            </span>
          ))
        )}
      </div>
    </div>
  );
}
