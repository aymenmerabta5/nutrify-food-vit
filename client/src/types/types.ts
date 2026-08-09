/*
 *   Copyright (c) 2025 Aimen Merabta
 *   All rights reserved.
 *   Strict Notice: Unauthorized copying, use, or distribution of this code is strictly prohibited. Violators may be prosecuted and reported to law enforcement.
 */

export interface PredictionResult {
  class: string;
  class_index: number;
  confidence: string;
  "inference_time (s)": string;
}
