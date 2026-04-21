import { useRef, useState } from "react";

export default function UploadPicker({
  accept,
  files,
  onChange,
  label,
  hint,
}: {
  accept: string;
  files: File[];
  onChange: (files: File[]) => void;
  label: string;
  hint?: string;
}) {
  const inputRef = useRef<HTMLInputElement>(null);
  const [dragOver, setDragOver] = useState(false);

  return (
    <div style={{ display: "grid", gap: 6 }}>
      <span style={{ fontSize: 12, color: "#9aa0a6" }}>
        {label}
        {hint && <em style={{ color: "#7a7a7a", marginLeft: 8 }}>- {hint}</em>}
      </span>
      <div
        onClick={() => inputRef.current?.click()}
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          const list = Array.from(e.dataTransfer.files);
          if (list.length) onChange([...files, ...list]);
        }}
        style={{
          border: `1px dashed ${dragOver ? "#8ab4f8" : "#3a3a3a"}`,
          background: dragOver ? "#1a2030" : "#111",
          borderRadius: 4,
          padding: 12,
          cursor: "pointer",
          fontSize: 13,
          color: "#c1c1c1",
          textAlign: "center",
        }}
      >
        Click or drop files here
      </div>
      <input
        ref={inputRef}
        type="file"
        accept={accept}
        multiple
        hidden
        onChange={(e) => {
          const list = Array.from(e.target.files ?? []);
          if (list.length) onChange([...files, ...list]);
          e.target.value = "";
        }}
      />
      {files.length > 0 && (
        <ul style={{ margin: 0, padding: 0, listStyle: "none", fontSize: 13 }}>
          {files.map((f, i) => (
            <li
              key={`${f.name}-${i}`}
              style={{
                display: "flex",
                justifyContent: "space-between",
                padding: "2px 0",
                color: "#c1c1c1",
              }}
            >
              <span>
                <code>{f.name}</code>{" "}
                <span style={{ color: "#7a7a7a" }}>({(f.size / 1024).toFixed(1)} kB)</span>
              </span>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onChange(files.filter((_, j) => j !== i));
                }}
                style={{
                  background: "transparent",
                  border: "none",
                  color: "#7a7a7a",
                  cursor: "pointer",
                }}
              >
                remove
              </button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}
