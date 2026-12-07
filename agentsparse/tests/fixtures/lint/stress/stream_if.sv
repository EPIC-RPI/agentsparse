// Stress fixture helper: the interface interface_port uses (not a module).
interface stream_if;
  logic [7:0] data;
  modport src(output data);
endinterface
