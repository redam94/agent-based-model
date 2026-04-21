export default function ProgressBar({ iteration, total }: { iteration: number; total: number }) {
  const pct = total > 0 ? Math.min(100, (iteration / total) * 100) : 0;
  return (
    <div
      style={{
        width: "100%",
        maxWidth: 480,
        height: 8,
        background: "#262626",
        borderRadius: 4,
        overflow: "hidden",
      }}
    >
      <div
        style={{
          width: `${pct}%`,
          height: "100%",
          background: "#2a5088",
          transition: "width 120ms linear",
        }}
      />
    </div>
  );
}
