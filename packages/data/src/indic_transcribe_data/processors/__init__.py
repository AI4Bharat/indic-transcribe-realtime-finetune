"""Built-in processors, registered under the static `itdb.processors.*` namespace (D-24)."""
from ..audio.processor import AudioCanonicalizer
from ..config.registry import PROCESSORS
from ..ingest.processor import Ingest
from ..qa.finalize import Finalize
from ..qa.processor import QualityGate
from ..text.processor import ScriptAwareNormalizer
from ..text.realtime_processor import RealtimeTextNormalizer
from ..longform.stage import LongformExpand
from ..flex.stage import FlexValidate
from ..attest.stage import BackHalf

for _cls in (Ingest, AudioCanonicalizer, LongformExpand, ScriptAwareNormalizer, RealtimeTextNormalizer, QualityGate, FlexValidate, Finalize, BackHalf):
    if _cls.name not in PROCESSORS.names():
        PROCESSORS.register(_cls.name, _cls)
