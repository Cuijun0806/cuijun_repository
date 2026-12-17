package DataType;//导入包
import java.util.Scanner;
public class variableDemo {
    public static void main(String[] args) {
        int a = 10;
        double b = 20;
        System.out.println(a + b);
        System.out.println(a - b);
        System.out.println(a * b);
        System.out.println(a / b);
        b = b - 10;
        System.out.println(a % b);

        //获取系统信息
        System.out.println("系统信息：");
        System.out.println("操作系统：" + System.getProperty("os.name"));
        System.out.println("Java版本：" + System.getProperty("java.version"));

        //键盘输入
        Scanner sc = new Scanner(System.in);
        System.out.println("请输入一个整数：");
        int input = sc.nextInt();
        System.out.println("您输入的整数是：" + input);
        //关闭Scanner
        sc.close();
    }
}
