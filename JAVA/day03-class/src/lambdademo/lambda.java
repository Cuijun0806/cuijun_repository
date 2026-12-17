package lambdademo;

import java.util.Arrays;

public class lambda {
    public static void main(String[] args) {
        //匿名内部类
        Animal a = new Animal(){
            public void cry(){
                System.out.println("小猫咪在叫");
            }
        };
        a.cry();

        //lambda表达式：()->{}，并不能简化所有的匿名内部类，只能替代函数式接口的匿名内部类
        Animal2 a2 = () -> {
            System.out.println("大猫咪在叫");
        };
        a2.cry();

        System.out.println("=====方法引用演示=====");

        //1. Lambda表达式方式
        Calculator c1 = (x, y) -> Animal3.sum(x, y);
        int result1 = c1.calculate(10, 20);
        System.out.println("Lambda方式结果: " + result1);

        //2. 静态方法引用方式（更简洁）
        Calculator c2 = Animal3::sum;
        int result2 = c2.calculate(10, 20);
        System.out.println("方法引用方式结果: " + result2);

        //3. 直接调用静态方法
        int result3 = Animal3.sum(10, 20);
        System.out.println("直接调用结果: " + result3);

        //4. 实例方法引用方式
        Animal3 a3 = new Animal3(0);
        Calculator c3 = a3::diff;
        int result4 = c3.calculate(10, 20);
        System.out.println("实例方法引用结果: " + result4);

        //5. 构造方法引用方式
        AnimalFactory factory = Animal3::new;
        Animal3 animal = factory.create(100);
        System.out.println("构造方法引用结果: " + animal.getA());

        //6. 特定类型引用方式
        String[] s = {"Hello", "World","java","lambda","app",
                        "python","sql","cpp","html","曹操"};
        Arrays.sort(s,String::compareToIgnoreCase);
        System.out.println(Arrays.toString(s));
    }
}

abstract class Animal {
    abstract void cry();
}

interface Animal2 {
    void cry();
}

interface Calculator {
    int calculate(int a, int b);
}

interface AnimalFactory {
    Animal3 create(int a);
}

class Animal3 {
    private int a;

    public Animal3(int a) {
        this.a = a;
    }

    public static int sum(int a, int b){
        return a + b;
    }

    public int diff(int a, int b){
        return a - b;
    }

    public int getA(){
        return a;
    }

    public void setA(int a){
        this.a = a;
    }
}