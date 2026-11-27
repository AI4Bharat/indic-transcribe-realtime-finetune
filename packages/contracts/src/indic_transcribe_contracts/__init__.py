"""indic-transcribe-contracts: shared contracts for the indic-transcribe repositories."""
from .hub import ModelFetchError, extract_tokenizer, fetch_model, resolve_model, tokenizer_dir_for
from .languages import (CORE_LANGUAGES, FLEX_LANGUAGES, LANGUAGES, MODELS, REALTIME_LANGUAGES, Language, expected_scripts,
                        get_language, is_supported, languages_for)
from .lockgen import build_lock, load_lock, prompt_schema_hash, verify_lock
from .modes import (MODES, Mode, get_mode, mode_from_flags, mode_from_nemo_flags, modes_for, prompt_tokens,
                    resolve_doc_alias)
from .reason_codes import REASON_CODES, severity
from .schemas import SCHEMA_NAMES, load_schema
from .scripts import SCRIPTS, residual_digits, script_purity
from .targets import TargetRegistry, check_target_name
from .text_checks import check_target_text
from .realtime import RealtimeTokenizerGate, check_realtime_text
from .tokenizer_lock import TOKENIZER_LOCK, TokenizerGate, tokenizer_gate, tokenizer_hash, verify_tokenizer_dir
from .validators import (ContractError, assert_valid, validate, validate_attestation, validate_canonical_row,
                         validate_nemo_row, validate_qa_sidecar, validate_realtime_row, validate_run_manifest)
from .version import CONTRACT_VERSION, CONTRACTS_DEPENDENCY, PACKAGE_VERSION

__version__ = PACKAGE_VERSION
