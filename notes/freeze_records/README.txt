Freeze records and original frozen files

FROZEN_second_corpus.txt and FROZEN_third_corpus.txt are the freeze records
written before the Sapsucker Woods and western US runs, kept verbatim. The
times and hashes in them are those cited in the Supplementary Methods.

originals/ holds the files those records hash, byte for byte. Each file
name ends with the first eight hex digits of its hash. To check them, run
this from this folder:  sha256sum -c SHA256_at_freeze

The copies under code/ are the same programs prepared for release. They
differ from these originals only in comments, docstrings, file paths and
identifier names (for example referee -> verifier, YARDSONG_* -> SONGSIEVE_*
environment variables, r6t -> threshold_comparators). No computation was
changed. The originals keep the authors' local paths and are provenance,
not replay instructions.
