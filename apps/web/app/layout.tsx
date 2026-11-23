import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "AI Academic Integrity & Controllable Rewriting Platform",
  description: "Cross-platform Next.js 16 studio powered by custom models: Plagiarism, AI Detection, Paraphraser, Humanizer.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-neutral-950 text-neutral-100 antialiased">
        {children}
      </body>
    </html>
  );
}
