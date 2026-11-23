export interface PDFCoordinateBox {
  id: string;
  page: number;
  x: number;
  y: number;
  width: number;
  height: number;
  label?: string;
  type: "plagiarism" | "ai" | "warning";
}

export interface PDFViewerProps {
  pdfUrl?: string;
  pdfData?: Uint8Array | null;
  coordinateBoxes: PDFCoordinateBox[];
  activeHighlightId?: string | null;
  onBoxClick?: (box: PDFCoordinateBox) => void;
  scale?: number;
}
