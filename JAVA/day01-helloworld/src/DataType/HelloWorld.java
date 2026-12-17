package DataType;

public class HelloWorld {
    //程序入口main方法，固定写法

    public static void main(String[] args) {

        System.out.println("Hello World！我的第一个Java程序");
//        printHelloWorld();
//        System.out.println(sum(5, 3));
//        System.out.println(getRandomNumber());
        System.out.println(generateFourDigitCode());
    }
    //打印三行helloworld

    public static void printHelloWorld() {
        System.out.println("Hello World2！");
        System.out.println("Hello World！");
        System.out.println("Hello World！");
    }
    //求a,b的和
    public static int sum(int a,int b
    ) {
        int sum = a + b;
        return sum;
    }
    //生成一个随机数，范围是1-100
    public static int getRandomNumber() {
        return (int) (Math.random() * 100 + 1);
    }

    //生成一个四位数随机代码，范围是1000-9999
    public static int generateFourDigitCode() {
        return (int) (Math.random() * 9000 + 1000);
    }

}