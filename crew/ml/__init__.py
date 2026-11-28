"""Jobs that need machine-learning packages. They run OUTSIDE the main tick, in their own workflow, and import those packages only
inside the functions that use them, so `import crew.ml...` works with the standard library alone (the main tests run anywhere)."""
