def get_input():
    print("Enter student marks:")
    math = int(input("Math: "))
    science = int(input("Science: "))
    english = int(input("English: "))
    return math, science, english


def predict_career(math, science, english):
    avg = (math + science + english) / 3

    # Simple logic (dummy model)
    if avg >= 85:
        return [
            ("Software Engineer", 85),
            ("Data Scientist", 82),
            ("AI Engineer", 80)
        ]
    elif avg >= 70:
        return [
            ("Data Analyst", 78),
            ("Business Analyst", 75),
            ("Software Developer", 72)
        ]
    else:
        return [
            ("Graphic Designer", 70),
            ("Content Writer", 68),
            ("Digital Marketer", 65)
        ]


def main():
    math, science, english = get_input()

    print("\nProcessing...\n")

    results = predict_career(math, science, english)

    print("Top Career Suggestions:\n")
    for i, (career, score) in enumerate(results, start=1):
        print(f"{i}. {career} ({score}%)")


if __name__ == "__main__":
    main()