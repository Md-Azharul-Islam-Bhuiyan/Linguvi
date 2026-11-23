import React from "react";
import { PDFViewerProps, PDFCoordinateBox } from "./types";
import { scaleGROBIDCoordinates } from "./coordinateProjection";

export const PDFViewer: React.FC<PDFViewerProps> = ({
  pdfUrl,
  coordinateBoxes,
  activeHighlightId,
  onBoxClick,
  scale = 1.0,
}) => {
  return (
    <div className="relative w-full h-full min-h-[450px] bg-neutral-900 rounded-lg border border-border p-4 overflow-auto flex flex-col items-center">
      <div className="relative w-[595px] min-h-[842px] bg-white text-neutral-900 shadow-2xl rounded p-12">
        <div className="flex items-center justify-between pb-4 border-b border-neutral-200 mb-6">
          <span className="text-xs uppercase tracking-wider font-semibold text-neutral-400">PDF Coordinate Overlay Surface</span>
          <span className="text-xs text-neutral-500">Page 1 of 1</span>
        </div>

        {/* Projected GROBID Bounding Box Overlay Layer */}
        {coordinateBoxes.map((box) => {
          const projected = scaleGROBIDCoordinates(box, scale, 595, 842);
          const isActive = box.id === activeHighlightId;

          const colorClasses = {
            plagiarism: "bg-rose-500/25 border-rose-500 text-rose-700",
            ai: "bg-cyan-500/25 border-cyan-500 text-cyan-700",
            warning: "bg-amber-500/25 border-amber-500 text-amber-700",
          }[box.type];

          return (
            <div
              key={box.id}
              onClick={() => onBoxClick && onBoxClick(box)}
              style={{
                left: `${projected.left}px`,
                top: `${projected.top}px`,
                width: `${projected.width}px`,
                height: `${projected.height}px`,
              }}
              className={`absolute border-2 rounded cursor-pointer transition-all ${colorClasses} ${
                isActive ? "ring-4 ring-offset-2 ring-primary animate-pulse" : "hover:opacity-90"
              }`}
              title={`${box.label || box.type.toUpperCase()}`}
            >
              {box.label && (
                <span className="absolute -top-3 left-1 text-[9px] font-bold px-1 bg-black text-white rounded">
                  {box.label}
                </span>
              )}
            </div>
          );
        })}

        <div className="text-sm leading-relaxed text-neutral-800 space-y-4">
          <p>
            Academic integrity verification requires deterministic coordinate mapping between extracted TEI XML and visual rendering canvas. The GROBID parser extracts bounding boxes (page, x, y, width, height) which are projected directly over the PDF surface.
          </p>
          <p>
            Users can click any Source Card or segment breakdown in the inspector rail to pulse the exact highlight box and review attribution in its original publication layout.
          </p>
        </div>
      </div>
    </div>
  );
};
