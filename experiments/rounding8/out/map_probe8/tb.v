`timescale 1ns/1ps
module tb;
  reg [7:0] a, b; wire [15:0] p; integer i, j, bad;
  mult dut(.a(a), .b(b), .product(p));
  initial begin
    bad = 0;
    for (i = 0; i < 256; i = i + 1)
      for (j = 0; j < 256; j = j + 1) begin
        a = i; b = j; #1;
        if (p !== i * j) begin
          if (bad < 5) $display("FAIL a=%0d b=%0d p=%0d exp=%0d", i, j, p, i * j);
          bad = bad + 1;
        end
      end
    if (bad == 0) $display("ALL PASS"); else $display("FAILURES: %0d", bad);
    $finish;
  end
endmodule
