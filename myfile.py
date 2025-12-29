
print("Option 1 : Add")
print("Option 2 : Multiply\n")


userChoice = int(input("Enter your choice: "))
print("your choice is ",userChoice)
print("\n")
var1 = int(input("enter the first number: "))
var2 = int(input("enter the second number: "))



def addSum(var1, var2):
     sumResult=var1 + var2
     return sumResult


def multi(var1, var2):
     multResult=var1 * var2
     return multResult


if userChoice == 1:
    printSum=addSum(var1, var2)
    print("sum value is", printSum)

elif userChoice == 2:
    printMult=multi(var1, var2)
    print("multiplication value is", printMult)