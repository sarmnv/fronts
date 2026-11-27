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

module AND2_X1(A1, A2, ZN);
  input A1, A2;
  output ZN;
  assign ZN = (A1 & A2);
endmodule

module AND3_X1(A1, A2, A3, ZN);
  input A1, A2, A3;
  output ZN;
  assign ZN = ((A1 & A2) & A3);
endmodule

module AOI21_X1(A, B1, B2, ZN);
  input A, B1, B2;
  output ZN;
  assign ZN = ~(A | (B1 & B2));
endmodule

module AOI22_X1(A1, A2, B1, B2, ZN);
  input A1, A2, B1, B2;
  output ZN;
  assign ZN = ~((A1 & A2) | (B1 & B2));
endmodule

module INV_X1(A, ZN);
  input A;
  output ZN;
  assign ZN = ~A;
endmodule

module NAND2_X1(A1, A2, ZN);
  input A1, A2;
  output ZN;
  assign ZN = ~(A1 & A2);
endmodule

module NAND3_X1(A1, A2, A3, ZN);
  input A1, A2, A3;
  output ZN;
  assign ZN = ~((A1 & A2) & A3);
endmodule

module NAND4_X1(A1, A2, A3, A4, ZN);
  input A1, A2, A3, A4;
  output ZN;
  assign ZN = ~(((A1 & A2) & A3) & A4);
endmodule

module NOR2_X1(A1, A2, ZN);
  input A1, A2;
  output ZN;
  assign ZN = ~(A1 | A2);
endmodule

module NOR3_X1(A1, A2, A3, ZN);
  input A1, A2, A3;
  output ZN;
  assign ZN = ~((A1 | A2) | A3);
endmodule

module OAI211_X1(A, B, C1, C2, ZN);
  input A, B, C1, C2;
  output ZN;
  assign ZN = ~(((C1 | C2) & A) & B);
endmodule

module OAI21_X1(A, B1, B2, ZN);
  input A, B1, B2;
  output ZN;
  assign ZN = ~(A & (B1 | B2));
endmodule

module OAI221_X1(A, B1, B2, C1, C2, ZN);
  input A, B1, B2, C1, C2;
  output ZN;
  assign ZN = ~(((C1 | C2) & A) & (B1 | B2));
endmodule

module OR2_X1(A1, A2, ZN);
  input A1, A2;
  output ZN;
  assign ZN = (A1 | A2);
endmodule

module XNOR2_X1(A, B, ZN);
  input A, B;
  output ZN;
  assign ZN = ~(A ^ B);
endmodule

module XOR2_X1(A, B, Z);
  input A, B;
  output Z;
  assign Z = (A ^ B);
endmodule
