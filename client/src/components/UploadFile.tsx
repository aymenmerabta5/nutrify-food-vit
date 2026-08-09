/*
 *   Copyright (c) 2025 Aimen Merabta
 *   All rights reserved.
 *   Strict Notice: Unauthorized copying, use, or distribution of this code is strictly prohibited. Violators may be prosecuted and reported to law enforcement.
 */
"use client";

import { AlertCircleIcon, ImageIcon, UploadIcon, XIcon } from "lucide-react";

import { useFileUpload } from "@/hooks/use-file-upload";
import { Button } from "@/components/ui/button";
import { useEffect, useState } from "react";
import { PredictionResult } from "@/types/types";

export default function UploadFile() {
  const maxSizeMB = 2;
  const maxSize = maxSizeMB * 1024 * 1024;
  const [data, setData] = useState<PredictionResult | null>(null);
  const [
    { files, isDragging, errors },
    {
      handleDragEnter,
      handleDragLeave,
      handleDragOver,
      handleDrop,
      openFileDialog,
      removeFile,
      getInputProps,
      getFile,
    },
  ] = useFileUpload({
    accept: "image/svg+xml,image/png,image/jpeg,image/jpg,image/gif",
    maxSize,
    maxFiles: 1,
  });
  const previewUrl = files[0]?.preview || null;
  const fileName = files[0]?.file.name || null;

  useEffect(() => {
    const currentFile = getFile();
    if (currentFile) {
      const getPrediction = async () => {
        const formData = new FormData();
        formData.append("file", currentFile);
        const response = await fetch("http://localhost:8000/predict", {
          method: "POST",
          body: formData,
        });
        const data: PredictionResult = await response.json();
        return data;
      };
      getPrediction().then(setData);
    } else {
      if (data) {
        setData(null);
      }
    }
  }, [files[0], getFile]);

  return (
    <div className="flex flex-col gap-5 w-full items-center justify-center">
      <div className="w-[90%] flex flex-col gap-2 bg-white rounded-2xl">
        <div className="relative">
          {/* Drop area */}
          <div
            onDragEnter={handleDragEnter}
            onDragLeave={handleDragLeave}
            onDragOver={handleDragOver}
            onDrop={handleDrop}
            data-dragging={isDragging || undefined}
            className="border-input data-[dragging=true]:bg-accent/50 has-[input:focus]:border-ring has-[input:focus]:ring-ring/50 relative flex min-h-52 flex-col items-center justify-center overflow-hidden rounded-xl border border-dashed p-4 transition-colors has-[input:focus]:ring-[3px]"
          >
            <input
              {...getInputProps()}
              className="sr-only"
              aria-label="Upload image file"
            />
            {previewUrl ? (
              <div className="absolute inset-0 flex items-center justify-center p-4">
                <img
                  src={previewUrl}
                  alt={files[0]?.file?.name || "Uploaded image"}
                  className="mx-auto max-h-full rounded object-contain"
                />
              </div>
            ) : (
              <div className="flex flex-col items-center justify-center px-4 py-3 text-center">
                <div
                  className="bg-background mb-2 flex size-11 shrink-0 items-center justify-center rounded-full border"
                  aria-hidden="true"
                >
                  <ImageIcon className="size-4 opacity-60" />
                </div>
                <p className="mb-1.5 text-sm font-medium">
                  Drop your image here
                </p>
                <p className="text-muted-foreground text-xs">
                  SVG, PNG, JPG or GIF (max. {maxSizeMB}MB)
                </p>
                <Button
                  disabled={!!files[0]}
                  variant="outline"
                  className="mt-4"
                  onClick={openFileDialog}
                >
                  <UploadIcon
                    className="-ms-1 size-4 opacity-60"
                    aria-hidden="true"
                  />
                  Select image
                </Button>
              </div>
            )}
          </div>

          {previewUrl && (
            <div className="absolute top-4 right-4">
              <button
                type="button"
                className="focus-visible:border-ring focus-visible:ring-ring/50 z-50 flex size-8 cursor-pointer items-center justify-center rounded-full bg-black/60 text-white transition-[color,box-shadow] outline-none hover:bg-black/80 focus-visible:ring-[3px]"
                onClick={() => removeFile(files[0]?.id)}
                aria-label="Remove image"
              >
                <XIcon className="size-4" aria-hidden="true" />
              </button>
            </div>
          )}
        </div>

        {errors.length > 0 && (
          <div
            className="text-destructive flex items-center gap-1 text-xs"
            role="alert"
          >
            <AlertCircleIcon className="size-3 shrink-0" />
            <span>{errors[0]}</span>
          </div>
        )}
      </div>
      {data && (
        <div className="flex flex-col gap-5">
          <h1 className="text-4xl">
            Guess is:{" "}
            <strong className="font-serif text-green-600 font-bold">
              {data.class.replace("_", " ")}
            </strong>
          </h1>
          <p className="text-4xl">Confidence: {data.confidence}</p>
          <p className="text-4xl">
            Inference Time: {data["inference_time (s)"]}
          </p>
        </div>
      )}
    </div>
  );
}
