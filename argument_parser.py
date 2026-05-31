import argparse

def argument_parser():
    parser = argparse.ArgumentParser(
        description = "Document clustering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog = """
        Examples:
        python main.py -file data/sygnalisci_obowiazki_zakazy.txt -model herbert
        """
    )

    parser.add_argument(
        "-file",
        required=True,
        metavar="TEXT_FILE",
        help="Path to input text file"
    )
    parser.add_argument(
        "-model",
        required=True,
        choices=["fasttext", "herbert", "sbert"],
        default="sbert",
        metavar="NLP_MODEL",
        help="NLP model for embeddings: fasttext, herbert or sbert"
    )

    return parser.parse_args()

