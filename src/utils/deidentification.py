"""De-identification utilities for medical text."""

import logging
import re
from typing import Any, Dict, List, Optional, Set

try:
    from presidio_analyzer import AnalyzerEngine
    from presidio_anonymizer import AnonymizerEngine
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("Presidio not available. Install with: pip install presidio-analyzer presidio-anonymizer")

logger = logging.getLogger(__name__)


class Deidentifier:
    """De-identifier for medical text using regex patterns and Presidio."""

    def __init__(self, use_presidio: bool = True) -> None:
        """Initialize the de-identifier.

        Args:
            use_presidio: Whether to use Presidio for advanced de-identification
        """
        self.use_presidio = use_presidio and PRESIDIO_AVAILABLE
        
        if self.use_presidio:
            try:
                self.analyzer = AnalyzerEngine()
                self.anonymizer = AnonymizerEngine()
                logger.info("Presidio de-identification enabled")
            except Exception as e:
                logger.warning(f"Failed to initialize Presidio: {e}")
                self.use_presidio = False
        
        # Regex patterns for common PII
        self.patterns = {
            "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
            "phone": re.compile(r"\b\d{3}-\d{3}-\d{4}\b"),
            "email": re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b"),
            "mrn": re.compile(r"\bMRN\s*:?\s*\d+\b", re.IGNORECASE),
            "date": re.compile(r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
            "name": re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b"),
        }

    def deidentify(self, text: str, replacement_map: Optional[Dict[str, str]] = None) -> str:
        """De-identify text using regex patterns and Presidio.

        Args:
            text: Input text to de-identify
            replacement_map: Custom replacement mapping

        Returns:
            De-identified text
        """
        if replacement_map is None:
            replacement_map = {
                "ssn": "[SSN]",
                "phone": "[PHONE]",
                "email": "[EMAIL]",
                "mrn": "[MRN]",
                "date": "[DATE]",
                "name": "[NAME]",
            }

        deidentified_text = text

        # Use Presidio if available
        if self.use_presidio:
            try:
                deidentified_text = self._deidentify_with_presidio(text)
            except Exception as e:
                logger.warning(f"Presidio de-identification failed: {e}")
                deidentified_text = self._deidentify_with_regex(text, replacement_map)
        else:
            deidentified_text = self._deidentify_with_regex(text, replacement_map)

        return deidentified_text

    def _deidentify_with_presidio(self, text: str) -> str:
        """De-identify using Presidio.

        Args:
            text: Input text

        Returns:
            De-identified text
        """
        # Analyze text for PII
        results = self.analyzer.analyze(text=text, language="en")
        
        # Anonymize the text
        anonymized_result = self.anonymizer.anonymize(text=text, analyzer_results=results)
        
        return anonymized_result.text

    def _deidentify_with_regex(self, text: str, replacement_map: Dict[str, str]) -> str:
        """De-identify using regex patterns.

        Args:
            text: Input text
            replacement_map: Replacement mapping

        Returns:
            De-identified text
        """
        deidentified_text = text

        for pattern_name, pattern in self.patterns.items():
            if pattern_name in replacement_map:
                deidentified_text = pattern.sub(replacement_map[pattern_name], deidentified_text)

        return deidentified_text

    def get_pii_entities(self, text: str) -> List[Dict[str, Any]]:
        """Get PII entities found in text.

        Args:
            text: Input text

        Returns:
            List of PII entities
        """
        entities = []

        if self.use_presidio:
            try:
                results = self.analyzer.analyze(text=text, language="en")
                for result in results:
                    entities.append({
                        "entity_type": result.entity_type,
                        "start": result.start,
                        "end": result.end,
                        "text": text[result.start:result.end],
                        "confidence": result.score,
                    })
            except Exception as e:
                logger.warning(f"Presidio analysis failed: {e}")

        # Also check with regex patterns
        for pattern_name, pattern in self.patterns.items():
            for match in pattern.finditer(text):
                entities.append({
                    "entity_type": pattern_name.upper(),
                    "start": match.start(),
                    "end": match.end(),
                    "text": match.group(),
                    "confidence": 1.0,
                })

        return entities
