// Package:    fp_width_pkg
// Function:   Word type, sized from fp_base_pkg by a scoped name (no import).

package fp_width_pkg;
  localparam int WordBits = 2 * fp_base_pkg::LANES;  // bits per word
  typedef logic [WordBits-1:0] word_t;
endpackage
