from parser import argument_parser
from data_loader import read_data

parser = argument_parser()
data = read_data(parser.file)