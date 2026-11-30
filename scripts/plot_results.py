import csv 
import sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

classes = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Boot"]

def read_curve(path):
    with open(path) as f:
        return list(csv.DictReader(f))