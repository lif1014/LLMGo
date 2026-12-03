"""Dataset-answer reward with the original Chess-R1 format/language bonuses."""
import json
import threading

import chess

from .chess_r1 import extract_answer


def score_solution(response, ground_truth, english, *, finish_reason=None):
    if isinstance(ground_truth, str):
        ground_truth = json.loads(ground_truth)
    answer = extract_answer(response, ground_truth['board_fen'], finish_reason=finish_reason)
    correct = 0
    if answer.legal:
        # Labels are canonical SAN produced from the original UCI trajectory.
        # Compare moves on this FEN, never the boxed text or the entire solution.
        expected = chess.Board(ground_truth['board_fen']).parse_san(ground_truth['next_move_san'])
        correct = int(answer.uci == expected.uci())
    language = bool(english(response)) if answer.format_valid else False
    fmt = int(answer.format_valid)
    return {'score': correct + .1 * fmt + .1 * language,
            'puzzle_id': ground_truth['id'], 'q': 0., 'format': fmt,
            'english': int(language), 'legal': int(answer.legal),
            'solution_correct': correct, 'oracle_top1': 0, 'q_gap': 0.,
            'san': answer.san or '', 'uci': answer.uci or '', 'parse_error': answer.error or ''}


class SolutionOracle:
    """CPU service: loads the unchanged language detector, no chess model/JAX."""
    parameter_count = 0

    def __init__(self):
        import spacy
        import spacy_fastlang  # registers the original language detector
        self.nlp = spacy.blank('en')
        self.nlp.max_length = 300000
        self.nlp.add_pipe('language_detector')
        self.lock = threading.Lock()

    def english(self, text):
        doc = self.nlp(text)
        return doc._.language == 'en' and doc._.language_score >= .9

    def score(self, body):
        with self.lock:
            return score_solution(body['response'], body['ground_truth'], self.english,
                                  finish_reason=body.get('finish_reason'))


def oracle_command(recipe, output):
    """Opt-in solution mode; legacy recipes keep the original dense backend."""
    from pathlib import Path
    command = [recipe['teacher_python'], '-m', 'llmgo.training.chess_r1_oracle',
               '--output', str(Path(output)/'oracle')]
    if recipe.get('reward_mode') == 'solution_match':
        return command + ['--reward-mode', 'solution_match']
    return command + ['--upstream', recipe['teacher_upstream'],
                      '--checkpoint', recipe['teacher_checkpoint']]
