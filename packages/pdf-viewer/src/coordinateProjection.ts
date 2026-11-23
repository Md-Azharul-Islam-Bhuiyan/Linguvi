import { PDFCoordinateBox } from "./types";

/**
 * Projects GROBID TEI points (page, x, y, w, h in 72 DPI points)
 * onto responsive HTML/SVG coordinates scaled to viewport resolution.
 */
export function scaleGROBIDCoordinates(
  box: PDFCoordinateBox,
  viewportScale: number,
  pageWidth: number,
  pageHeight: number
): { left: number; top: number; width: number; height: number } {
  // GROBID 72 DPI base points to viewport pixel coords
  const left = box.x * viewportScale;
  const top = box.y * viewportScale;
  const width = box.width * viewportScale;
  const height = box.height * viewportScale;

  return {
    left: Math.max(0, left),
    top: Math.max(0, top),
    width: Math.min(width, pageWidth * viewportScale - left),
    height: Math.min(height, pageHeight * viewportScale - top),
  };
}
