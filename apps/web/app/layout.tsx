import { Shell } from "@/components/shell";
import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "ParkSeg Benchmark — Mapping the spaces between buildings",
  description:
    "A reproducible benchmark for parking lot segmentation across unseen urban environments.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <Shell>{children}</Shell>
      </body>
    </html>
  );
}
