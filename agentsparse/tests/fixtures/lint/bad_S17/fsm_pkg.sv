// Lint fixture: the package the S17 fixture's module imports (a package is no module).

package fsm_pkg;
  typedef enum logic [1:0] {
    IDLE,
    RUN,
    DONE
  } st_t;
endpackage
