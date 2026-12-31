from rag_system import rag_chain

# Create a function taking input from the console to run rag function
feedback = ""

while True:
    print("Kindly input your question here: \n")
    feedback = input()

    if (feedback == 'exit'): break

    response = rag_chain.invoke(feedback)
    print('\n')
    print(response.text)
    print('\n')
