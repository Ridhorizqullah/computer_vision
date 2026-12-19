import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Driver Yawning Detection",
  description: "Cross-domain driver yawning detection web platform (FusionLiteNet)",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="id" className="dark">
      <body className="min-h-screen bg-slate-950 text-slate-100 antialiased">
        {children}
      </body>
    </html>
  );
}
