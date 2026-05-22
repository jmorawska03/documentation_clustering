import argparse

def argument_parser():
    parser = argparse.ArgumentParser(
        description = "Document clustering",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog = """
        Examples:
        python main.py -file data/sygnalisci_obowiazki_zakazy.txt
        """
    )

    parser.add_argument(
        "-file",
        required=True,
        metavar="TEXT_FILE",
        help="Path to input text file"
    )

    return parser.parse_args()

