import unittest
from testapp import add,sub,is_even,get_fruits,get_user,get_numbers,employee

def test_add():
    assert add(2,3)==5

def test_sub():
    assert sub(3,2)==1

def test_pass():
    assert 10==10
   

def make_upper(name):
    return name.upper()


def test_even():
    assert is_even(5)== False

def get_fruits():
    assert "apple" in get_fruits

def test_name():
    user=get_user()
    assert user["name"]=="shank"

def test_age():
    user=get_user()
    assert user["age"]==18


def test_first_value():
    data=get_numbers()
    assert data[0]==10

def test_employee():
    emp=employee()
    assert emp[0]=="shank"
    assert emp[1]==20

class TestDemo(unittest.TestCase):
    def addone(self):
        self.assertEqual(add(2,3),8)



if __name__=="__main__":
    unittest.main()