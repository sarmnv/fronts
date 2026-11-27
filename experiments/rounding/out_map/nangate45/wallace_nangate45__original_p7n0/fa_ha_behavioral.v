// behavioral models for the yosys lift only (not for STA)
module FA_X1(A, B, CI, S, CO);
  input A, B, CI; output S, CO;
  assign S = A ^ B ^ CI;
  assign CO = (A & B) | (A & CI) | (B & CI);
endmodule
module HA_X1(A, B, S, CO);
  input A, B; output S, CO;
  assign S = A ^ B;
  assign CO = A & B;
endmodule
