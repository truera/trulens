"""Few-shot examples passed to `CriteriaOutputSpaceMixin.generate_system_prompt`."""

import unittest

from trulens.feedback.templates import base as templates_base
from trulens.feedback.templates import quality as templates_quality
from trulens.feedback.templates import rag as templates_rag

_EXAMPLES = [({"question": "EXAMPLE_MARKER cats?", "context": "dogs"}, 0)]


def _formatted(examples) -> str:
    return templates_base.FewShotExamples.from_examples_list(
        examples
    ).format_examples()


class TestTemplateExamplesInSystemPrompt(unittest.TestCase):
    def test_examples_reach_default_prompt(self) -> None:
        # No criteria, instructions or output_space: the default prompt is used,
        # and the examples must still be appended to it.
        template = templates_rag.ContextRelevance
        original = template.system_prompt
        prompt = template.generate_system_prompt(
            min_score=0, max_score=3, examples=_EXAMPLES
        )
        self.assertEqual(prompt, original + _formatted(_EXAMPLES))
        self.assertIn("EXAMPLE_MARKER", prompt)
        self.assertIn("dogs", prompt)
        # The class attribute itself is not mutated.
        self.assertEqual(template.system_prompt, original)

    def test_examples_reach_default_prompt_for_other_templates(self) -> None:
        cases = (
            (
                templates_rag.Groundedness,
                {"premise": "EXAMPLE_MARKER", "hypothesis": "h"},
            ),
            (
                templates_rag.PromptResponseRelevance,
                {"prompt": "EXAMPLE_MARKER", "response": "r"},
            ),
        )
        for template, example_args in cases:
            with self.subTest(template=template.__name__):
                examples = [(example_args, 1)]
                prompt = template.generate_system_prompt(
                    min_score=0, max_score=3, examples=examples
                )
                self.assertEqual(
                    prompt, template.system_prompt + _formatted(examples)
                )

    def test_no_examples_keeps_default_prompt(self) -> None:
        for examples in (None, []):
            with self.subTest(examples=examples):
                prompt = templates_rag.ContextRelevance.generate_system_prompt(
                    min_score=0, max_score=3, examples=examples
                )
                self.assertEqual(
                    prompt, templates_rag.ContextRelevance.system_prompt
                )

    def test_examples_with_output_space_unchanged(self) -> None:
        # The generated branch already appended examples; it must keep doing so.
        prompt = templates_rag.ContextRelevance.generate_system_prompt(
            min_score=0,
            max_score=3,
            output_space="LIKERT_0_3",
            examples=_EXAMPLES,
        )
        self.assertTrue(prompt.endswith(_formatted(_EXAMPLES)))

    def test_malformed_examples_raise(self) -> None:
        # Examples are now read on this path, so malformed ones raise instead of
        # being silently ignored, matching the generated branch.
        with self.assertRaises(ValueError):
            templates_rag.ContextRelevance.generate_system_prompt(
                min_score=0, max_score=3, examples=["not a (dict, score) tuple"]
            )

    def test_template_without_examples_unchanged(self) -> None:
        prompt = templates_quality.Sentiment.generate_system_prompt(
            min_score=0, max_score=3
        )
        self.assertEqual(prompt, templates_quality.Sentiment.system_prompt)


if __name__ == "__main__":
    unittest.main()
