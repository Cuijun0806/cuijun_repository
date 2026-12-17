package stringdemo;

import java.util.Scanner;

public class StringDemo1 {
    public static void main(String[] args) {
        //方式1,创建字符串
        String str = "hello,崔崔";
        System.out.println("方式1,创建字符串");
        System.out.println(str);
        System.out.println(str.length());

        //方式2,创建字符串对象
        String str1 = new String("hello");
        System.out.println("方式2,创建字符串对象");
        System.out.println(str1);
        System.out.println(str1.length());

        //方式3,创建字符串数组
        String[] str2 = {"hello","world","java"};
        System.out.println("方式3,创建字符串数组");
        System.out.println(str2[2]);
        System.out.println(str2.length);
        //== 用于基本类型时，比较的是值
        //== 用于引用类型时，比较的是内存地址（引用）
        System.out.println("str1与str2[0]地址是否相等:"+(str1 == str2[0]));
        System.out.println("str1与str2[0]内容是否相等:"+(str1.equals(str2[0])));

        //方式4,创建字符串数组对象
        String[] str3 = new String[3];
        System.out.println("方式4,创建字符串数组对象");
        str3[0] = "hello";
        str3[1] = "world";
        str3[2] = "java";
        System.out.println(str3[2]);
        System.out.println(str3.length);

        //方式5,创建字节数组
        byte[] bytes = new byte[10];
        System.out.println("方式5,创建字节数组");
        System.out.println(bytes[0]);
        System.out.println(bytes.length);

        //实例
        Scanner sc = new Scanner(System.in);
        System.out.println("请输入您的手机号:");
        String str4 = sc.nextLine();
        System.out.println("您的手机号是:"+str4);
        System.out.println("您的手机号的长度是:"+str4.length());
        //substring(start,end) 从索引start开始，包含索引end
        String str5 = str4.substring(0,3) + "****" + str4.substring(7);
        System.out.println("系统显示的的手机号是:"+str5);


    }
}
